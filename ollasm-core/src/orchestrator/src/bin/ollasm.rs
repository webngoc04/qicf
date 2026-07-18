use clap::{Parser, Subcommand};
use std::path::PathBuf;
use ollasm_orchestrator::{QicfContext, QicfExecContext, QicfConverter, QicfCowTrainingContext};
use ollasm_orchestrator::BenchmarkResult;

#[derive(Parser)]
#[command(name = "ollasm", about = "OLLASM: Ontological Language Learning and Semantic Modeling")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Convert a GGUF/SafeTensors model to QICF format
    Compile {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "1000")]
        grid_scale: i32,
    },
    /// Run inference on a QICF model
    Run {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value = "256")]
        max_tokens: u32,
    },
    /// Live-training loop on a QICF model
    Train {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        data: PathBuf,
        #[arg(long, default_value = "100")]
        steps: u32,
    },
    /// Inspect a QICF model's structure
    Inspect {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        verbose: bool,
    },
    /// Start the API server
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Bidirectional sandwich generation (DNA/RNA-like synthesis)
    Sandwich {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        left: String,
        #[arg(short, long)]
        right: String,
        #[arg(short, long, default_value = "8")]
        middle: u32,
    },
    /// Performance benchmark & diagnostic harness
    Benchmark {
        #[arg(long)]
        cpu: bool,
        #[arg(long)]
        gpu: bool,
        #[arg(long)]
        memory: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Compile { input, output, grid_scale } =>
            cmd_compile(&input, output.as_deref(), grid_scale),
        Commands::Run { model, prompt, max_tokens } =>
            cmd_run(&model, &prompt, max_tokens),
        Commands::Train { model, data, steps } =>
            cmd_train(&model, &data, steps),
        Commands::Inspect { model, verbose } =>
            cmd_inspect(&model, verbose),
        Commands::Serve { model, host, port } =>
            cmd_serve(model.as_deref(), &host, port),
        Commands::Sandwich { model, left, right, middle } =>
            cmd_sandwich(&model, &left, &right, middle),
        Commands::Benchmark { cpu, gpu, memory } =>
            cmd_benchmark(cpu, gpu, memory),
    }
}

fn cmd_benchmark(cpu: bool, gpu: bool, memory: bool) {
    let mut all = Vec::new();

    if cpu || (!gpu && !memory) {
        println!("Running CPU benchmarks...");
        all.extend(ollasm_orchestrator::cpu_benchmark());
    }
    if gpu || (!cpu && !memory) {
        println!("Running GPU benchmarks...");
        all.extend(ollasm_orchestrator::gpu_benchmark());
    }
    if memory || (!cpu && !gpu) {
        println!("Running memory bandwidth benchmarks...");
        all.extend(ollasm_orchestrator::memory_benchmark());
    }

    println!();
    println!("{:<30} {:<12} {:>10} {:>14} {:>12}", "Kernel", "Arch", "GFLOPS", "BW (GB/s)", "Time (us)");
    println!("{}", "-".repeat(80));
    for r in &all {
        println!("{:<30} {:<12} {:>10.2} {:>14.2} {:>12.0}",
                 r.kernel, r.arch, r.gflops, r.bandwidth_gbs, r.time_us);
    }
}

fn cmd_compile(input: &std::path::Path, output: Option<&std::path::Path>, grid_scale: i32) {
    let out_path = match output {
        Some(p) => p.to_path_buf(),
        None => {
            let mut p = input.to_path_buf();
            p.set_extension("qicf");
            p
        }
    };

    let converter = QicfConverter::new(grid_scale);
    let path_str = out_path.to_string_lossy().to_string();
    if converter.write_qicf(&path_str) {
        println!("Compiled {} -> {} (grid_scale={})", input.display(), out_path.display(), grid_scale);
    } else {
        eprintln!("Error: compilation failed");
        std::process::exit(1);
    }
}

fn cmd_run(model: &std::path::Path, prompt: &str, max_tokens: u32) {
    let model_str = model.to_string_lossy();

    // Load QICF context first to enumerate blocks
    let qicf = match QicfContext::load(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    let exec = match QicfExecContext::new(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    // Auto-activate all blocks as shards
    let block_count = qicf.block_count();
    let mut activated = 0u32;
    for bid in 0..block_count {
        if exec.activate_shard(bid) { activated += 1; }
    }

    let tokens: Vec<i32> = prompt.bytes().map(|b| b as i32).collect();
    let token_count = tokens.len().min(2048);
    let tokens = &tokens[..token_count];

    println!("Model: {}", model.display());
    println!("Prompt: {} ({} tokens, max_tokens={})",
             if prompt.len() > 80 { format!("{}...", &prompt[..80]) } else { prompt.to_string() },
             token_count, max_tokens);
    println!("Shards activated: {activated}/{block_count}");

    exec.decode_prompt(tokens);
    exec.run();

    let active = exec.active_shard_count();
    println!("Active shards after run: {active}");

    // Show node data from each shard
    let ncnt = qicf.total_nodes();
    for i in 0..ncnt.min(5) {
        if let Some(data) = exec.get_node_data(i) {
            let info = qicf.get_node(i);
            println!("  Node[{i}] {} bytes (csum=0x{:x}):", data.len(), info.checksum);
            let show = data.len().min(32);
            for chunk in data[..show].chunks(16) {
                print!("    ");
                for b in chunk { print!("{b:02x} "); }
                println!();
            }
        }
    }
}

fn cmd_train(model: &std::path::Path, data: &std::path::Path, steps: u32) {
    let model_str = model.to_string_lossy();
    let qicf = match QicfContext::load(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    // Read training data file
    let train_data = match std::fs::read(data) {
        Ok(d) => d,
        Err(e) => { eprintln!("Error reading {}: {e}", data.display()); std::process::exit(1); }
    };

    let cow = match QicfCowTrainingContext::new(&qicf) {
        Some(tc) => tc,
        None => { eprintln!("Error: failed to init CoW training context"); std::process::exit(1); }
    };

    println!("Training: model={}, data={}, steps={steps}",
             model.display(), data.display());
    println!("Training data: {} bytes", train_data.len());
    println!("Model nodes: {}", qicf.total_nodes());

    for step in 0..steps {
        // Snapshot all nodes before modification
        let ncnt = qicf.total_nodes();
        for nid in 0..ncnt {
            cow.snapshot_node(nid);
        }

        // Write training data to node 0
        if !cow.write_node_data(0, &train_data) {
            eprintln!("  Step {step}: write_node_data failed, rolling back");
            cow.rollback();
            break;
        }

        // Verify integrity
        if !cow.verify_node(0) {
            eprintln!("  Step {step}: verification failed, rolling back");
            cow.rollback();
            break;
        }

        // Commit
        if !cow.commit() {
            eprintln!("  Step {step}: commit failed");
            break;
        }

        if (step + 1) % 10 == 0 || step == steps - 1 {
            println!("  Step {}/{}: snapshots={}, committed={}",
                     step + 1, steps,
                     cow.active_snapshot_count(),
                     cow.active_snapshot_count());
        }
    }

    println!("Training complete ({} steps)", steps);
}

fn cmd_inspect(model: &std::path::Path, verbose: bool) {
    let model_str = model.to_string_lossy();
    let ctx = match QicfContext::load(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    println!("=== QICF Model Inspection ===");
    println!("File:      {}", model.display());
    println!("Version:   {}", ctx.version());
    println!("Model:     {}", ctx.model_name());
    println!("Author:    {}", ctx.author());
    println!("Created:   {}", ctx.created_at());
    println!("Context:   {}", ctx.context_len());
    println!("EmbedDim:  {}", ctx.embed_dim());
    println!("Blocks:    {}", ctx.total_blocks());
    println!("Nodes:     {}", ctx.total_nodes());
    println!("TreeRoot:  {}", ctx.index_tree_root());

    let flags = ctx.algo_flags();
    if flags != 0 {
        let names = ollasm_orchestrator::describe_algo_flags(flags);
        println!("AlgoFlags: {} ({})", flags, names.join(" | "));
    }

    let bcnt = ctx.block_count();
    if bcnt > 0 {
        println!("\nBlocks ({}):", bcnt);
        for i in 0..bcnt {
            let b = ctx.get_block(i);
            let name = ollasm_orchestrator::block_name(&b);
            let desc = ollasm_orchestrator::block_desc(&b);
            print!("  [{}] name='{}'", i, name);
            if verbose {
                print!(" desc='{}'", desc);
                print!(" coord=({},{},{})-({},{},{})",
                       b.min_coord.x, b.min_coord.y, b.min_coord.z,
                       b.max_coord.x, b.max_coord.y, b.max_coord.z);
                print!(" tag=0x{:x}", b.tag_hash);
            }
            println!();
        }
    }

    let ncnt = ctx.total_nodes();
    if ncnt > 0 {
        println!("\nNodes ({}):", ncnt);
        for i in 0..ncnt.min(20) {
            let n = ctx.get_node(i);
            let qname = ollasm_orchestrator::quant_type_name(n.quant_type);
            print!("  [{}] coord=({},{},{})", i, n.coord.x, n.coord.y, n.coord.z);
            if verbose {
                print!(" tag=0x{:x}", n.tag_hash);
                print!(" type={}", qname);
                print!(" dims=[{}]", n.dims[..n.n_dims as usize].iter()
                    .map(|d| d.to_string()).collect::<Vec<_>>().join(","));
                print!(" csum=0x{:x}", n.checksum);
                print!(" off={} size={}", n.data_offset, n.data_size);
            }
            println!();
        }
        if ncnt > 20 {
            println!("  ... and {} more nodes", ncnt - 20);
        }
    }

    if verbose {
        let root = ctx.index_tree_root();
        if root != u64::MAX && root != 0 {
            println!("\nB-Tree Index Root: {}", root);
        }
        if ncnt > 0 {
            let sample = ctx.get_node(0);
            if sample.data_size > 0 && sample.data_size <= 64 {
                if let Some(data) = ctx.get_node_data(0) {
                    print!("Node0 data preview ({} bytes): ", data.len());
                    for &b in data.iter().take(16) {
                        print!("{:02x} ", b);
                    }
                    println!();
                }
            }
        }
    }
}

fn cmd_sandwich(model: &std::path::Path, left: &str, right: &str, middle: u32) {
    let model_str = model.to_string_lossy();
    let qicf = match QicfContext::load(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };
    let exec = match QicfExecContext::new(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };
    for bid in 0..qicf.block_count() {
        exec.activate_shard(bid);
    }

    let left_tokens: Vec<i32> = left.bytes().map(|b| b as i32).collect();
    let right_tokens: Vec<i32> = right.bytes().map(|b| b as i32).collect();
    let left_anchor = left_tokens.last().copied().unwrap_or(0);
    let right_anchor = right_tokens.first().copied().unwrap_or(0);

    exec.set_sandwich_anchors(left_anchor, right_anchor);
    let ok = exec.sandwich_generate(middle);
    if !ok {
        eprintln!("Sandwich generation failed (no overlapping glow nodes)");
        std::process::exit(1);
    }
    if let Some(output) = exec.get_sandwich_output() {
        let out_str: String = output.iter().map(|&t| std::char::from_u32(t as u32).unwrap_or('?')).collect();
        println!("Left anchor:  {}", left);
        println!("Right anchor: {}", right);
        println!("Middle tokens: {}", middle);
        println!("Generated:    {}", out_str);
    }
}

fn cmd_serve(model: Option<&std::path::Path>, host: &str, port: u16) {
    let model_path = model.map(|p| p.to_string_lossy().to_string());
    let grpc_port = port + 1;
    println!("Starting ollasm API server on http://{host}:{port}");
    println!("gRPC server on {host}:{grpc_port}");
    println!("Model: {}", model_path.as_deref().unwrap_or("(none)"));
    println!("Endpoints:");
    println!("  GET  /health");
    println!("  GET  /v1/models");
    println!("  POST /v1/chat/completions  (set stream=true for SSE)");
    println!("  gRPC ollasm.OllasmService at {host}:{grpc_port}");
    let config = ollasm_orchestrator::ServerConfig { model_path: model_path.clone() };
    let rt = tokio::runtime::Runtime::new().expect("Failed to create runtime");
    rt.block_on(async {
        let http_handle = tokio::spawn(async {
            ollasm_orchestrator::start_server(config).await;
        });
        let grpc_addr = format!("{host}:{grpc_port}");
        let grpc_handle = tokio::spawn(async {
            if let Err(e) = ollasm_orchestrator::start_grpc_server(model_path, grpc_addr).await {
                eprintln!("gRPC server error: {e}");
            }
        });
        tokio::select! {
            _ = http_handle => {},
            _ = grpc_handle => {},
        }
    });
}
