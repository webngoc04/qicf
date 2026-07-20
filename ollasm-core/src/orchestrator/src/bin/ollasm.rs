use clap::{Parser, Subcommand};
use std::path::PathBuf;
use ollasm_orchestrator::{
    QicfContext, QicfExecContext, QicfConverter, QicfCowTrainingContext,
    Vocab, Grammar, ChatMessage,
    apply_template, list_templates,
};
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
        #[arg(long, default_value = "0.8")]
        temperature: f32,
        #[arg(long, default_value = "40")]
        top_k: u32,
        #[arg(long, default_value = "0.9")]
        top_p: f32,
        #[arg(long, default_value_t = 1)]
        threads: i32,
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
        #[arg(long)]
        chat_template: Option<String>,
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
    /// Tokenize text using the vocabulary
    Tokenize {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        text: String,
    },
    /// Interactive chat with a QICF model
    Chat {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long, default_value = "llama3")]
        template: String,
        #[arg(long, default_value = "256")]
        max_tokens: u32,
        #[arg(long, default_value = "0.8")]
        temperature: f32,
        #[arg(long, default_value_t = 1)]
        threads: i32,
    },
    /// List available chat templates
    ListTemplates,
    /// Parse and test a GBNF grammar
    GrammarCheck {
        #[arg(short, long)]
        grammar: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Compile { input, output, grid_scale } =>
            cmd_compile(&input, output.as_deref(), grid_scale),
        Commands::Run { model, prompt, max_tokens, temperature, top_k, top_p, threads } =>
            cmd_run(&model, &prompt, max_tokens, temperature, top_k, top_p, threads),
        Commands::Train { model, data, steps } =>
            cmd_train(&model, &data, steps),
        Commands::Inspect { model, verbose } =>
            cmd_inspect(&model, verbose),
        Commands::Serve { model, host, port, chat_template } =>
            cmd_serve(model.as_deref(), &host, port, chat_template.as_deref()),
        Commands::Sandwich { model, left, right, middle } =>
            cmd_sandwich(&model, &left, &right, middle),
        Commands::Benchmark { cpu, gpu, memory } =>
            cmd_benchmark(cpu, gpu, memory),
        Commands::Tokenize { model, text } =>
            cmd_tokenize(&model, &text),
        Commands::Chat { model, template, max_tokens, temperature, threads } =>
            cmd_chat(&model, &template, max_tokens, temperature, threads),
        Commands::ListTemplates =>
            cmd_list_templates(),
        Commands::GrammarCheck { grammar } =>
            cmd_grammar_check(&grammar),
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
    let input_str = input.to_string_lossy().to_string();
    println!("Extracting and projecting weights from {}...", input.display());
    if !converter.from_gguf(&input_str) {
        eprintln!("Error: failed to extract/project weights from GGUF");
        std::process::exit(1);
    }

    let path_str = out_path.to_string_lossy().to_string();
    if converter.write_qicf(&path_str) {
        println!("Compiled {} -> {} (grid_scale={})", input.display(), out_path.display(), grid_scale);
    } else {
        eprintln!("Error: compilation failed");
        std::process::exit(1);
    }
}

fn cmd_run(model: &std::path::Path, prompt: &str, max_tokens: u32,
           temperature: f32, top_k: u32, top_p: f32, threads: i32) {
    let model_str = model.to_string_lossy();
    println!("Model: {}", model.display());

    let params = ollasm_orchestrator::SamplingParams {
        temperature, top_k, top_p,
        ..Default::default()
    };
    let mut gen = match ollasm_orchestrator::AutoregressiveGenerator::with_threads(&model_str, params, threads) {
        Ok(g) => g,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    match gen.generate(prompt, max_tokens) {
        Ok(tokens) => {
            let output = gen.vocab().decode(&tokens);
            println!("Generated ({} tokens):\n{}", tokens.len(), output);
        }
        Err(e) => { eprintln!("Generation error: {e}"); }
    }
}

#[repr(C)]
struct QicfVkRay {
    origin_x: f32, origin_y: f32, origin_z: f32,
    dir_x: f32, dir_y: f32, dir_z: f32,
    tmin: f32, tmax: f32,
    token_id: u32, query_id: u32,
}

#[repr(C)]
struct QicfVkFeedbackSignal {
    query_id: u32,
    target_node_id: u32,
    expected_energy: f32,
    actual_energy: f32,
}

fn cmd_train(model: &std::path::Path, data: &std::path::Path, steps: u32) {
    let model_str = model.to_string_lossy();
    let qicf = match QicfContext::load(&model_str) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };

    // Read training data file as text
    let corpus_text = match std::fs::read_to_string(data) {
        Ok(d) => d,
        Err(e) => { eprintln!("Error reading {}: {e}", data.display()); std::process::exit(1); }
    };

    let cow = match QicfCowTrainingContext::new(&qicf) {
        Some(tc) => tc,
        None => { eprintln!("Error: failed to init CoW training context"); std::process::exit(1); }
    };

    // Parse corpus lines by domain
    let mut cognitive = Vec::new();
    let mut linguistic = Vec::new();
    let mut emotional = Vec::new();

    for line in corpus_text.lines() {
        if line.starts_with("[Cognitive]") || line.starts_with("[Code-") {
            cognitive.push(line);
        } else if line.starts_with("[Linguistic-") {
            linguistic.push(line);
        } else if line.starts_with("[Emotional]") {
            emotional.push(line);
        }
    }

    let node_count = qicf.total_nodes();
    let block_count = qicf.block_count();
    println!("Training: model={}, data={}, steps={steps}",
             model.display(), data.display());
    println!("Corpus: {} lines (Cognitive: {}, Linguistic: {}, Emotional: {})",
             cognitive.len() + linguistic.len() + emotional.len(),
             cognitive.len(), linguistic.len(), emotional.len());
    println!("Model nodes: {}, blocks: {}", node_count, block_count);

    // Initialize Vulkan training context and load SPIR-V shaders
    let vk = ollasm_orchestrator::QicfVkContext::new().unwrap_or_else(|| {
        eprintln!("Error: failed to initialize Vulkan GPU training context");
        std::process::exit(1);
    });

    let locate_shader = |name: &str| -> String {
        let candidates = [
            format!("ollasm-core/src/kernels/glsl/{}", name),
            format!("src/kernels/glsl/{}", name),
            format!("../kernels/glsl/{}", name),
            format!("./{}", name),
        ];
        for path in &candidates {
            if std::path::Path::new(path).exists() {
                return path.clone();
            }
        }
        format!("../kernels/glsl/{}", name)
    };

    let sh_build = locate_shader("bvh_build.spv");
    let sh_ray = locate_shader("ray_activation_query.spv");
    let sh_att = locate_shader("bvh_attention.spv");
    let sh_back = locate_shader("bvh_backward.spv");

    println!("Loading Vulkan shaders:\n  bvh_build: {}\n  ray_activation_query: {}\n  bvh_attention: {}\n  bvh_backward: {}",
             sh_build, sh_ray, sh_att, sh_back);

    if !vk.load_shader(&sh_build, 0) {
        eprintln!("Error: failed to load bvh_build shader at {}", sh_build);
        std::process::exit(1);
    }
    if !vk.load_shader(&sh_ray, 0) {
        eprintln!("Error: failed to load ray_activation_query shader at {}", sh_ray);
        std::process::exit(1);
    }
    if !vk.load_shader(&sh_att, 0) {
        eprintln!("Error: failed to load bvh_attention shader at {}", sh_att);
        std::process::exit(1);
    }
    if !vk.load_shader(&sh_back, 0) {
        eprintln!("Error: failed to load bvh_backward shader at {}", sh_back);
        std::process::exit(1);
    }

    if !vk.create_bvh_pipeline() {
        eprintln!("Error: failed to create Vulkan BVH pipeline");
        std::process::exit(1);
    }
    if !vk.create_ray_pipeline() {
        eprintln!("Error: failed to create Vulkan ray pipeline");
        std::process::exit(1);
    }
    if !vk.create_attention_pipeline() {
        eprintln!("Error: failed to create Vulkan attention pipeline");
        std::process::exit(1);
    }
    if !vk.create_backward_pipeline() {
        eprintln!("Error: failed to create Vulkan backward pipeline");
        std::process::exit(1);
    }

    // Prepare BVH build arrays from current model blocks
    let mut block_ids = Vec::new();
    let mut node_offsets = Vec::new();
    let mut node_counts = Vec::new();
    let mut aabbs = Vec::new();
    for i in 0..block_count {
        let b = qicf.get_block(i);
        block_ids.push(i as u64);
        aabbs.push(b.min_coord.x as f32);
        aabbs.push(b.min_coord.y as f32);
        aabbs.push(b.min_coord.z as f32);
        aabbs.push(b.max_coord.x as f32);
        aabbs.push(b.max_coord.y as f32);
        aabbs.push(b.max_coord.z as f32);

        let mut first_node = None;
        let mut count = 0;
        for nid in 0..node_count {
            let n = qicf.get_node(nid);
            if n.coord.x >= b.min_coord.x && n.coord.x <= b.max_coord.x &&
               n.coord.y >= b.min_coord.y && n.coord.y <= b.max_coord.y &&
               n.coord.z >= b.min_coord.z && n.coord.z <= b.max_coord.z {
                if first_node.is_none() {
                    first_node = Some(nid as u64);
                }
                count += 1;
            }
        }
        node_offsets.push(first_node.unwrap_or(0) as u64);
        node_counts.push(count as u64);
    }

    println!("Parsed blocks node mapping:");
    for i in 0..block_count {
        println!("  Block {}: node_offset={}, node_count={}", i, node_offsets[i as usize], node_counts[i as usize]);
    }

    let aabbs_bytes = unsafe {
        std::slice::from_raw_parts(aabbs.as_ptr() as *const u8, aabbs.len() * 4)
    };

    if !vk.build_bvh(qicf.as_ptr(), aabbs_bytes, &block_ids, &node_offsets, &node_counts, block_count) {
        eprintln!("Error: failed to build model BVH on Vulkan device");
        std::process::exit(1);
    }

    // Snapshot all nodes once before training
    for nid in 0..node_count {
        cow.snapshot_node(nid);
    }

    for step in 0..steps {
        let mut had_error = false;

        // Perform Vulkan-based 3D Spatial backpropagation on all nodes
        for nid in 0..node_count {
            let n = qicf.get_node(nid);

            let n_x = n.coord.x as f32;
            let n_y = n.coord.y as f32;
            let n_z = n.coord.z as f32;

            // Project query ray from origin (0,0,0) toward the target node's spatial position
            let len = (n_x*n_x + n_y*n_y + n_z*n_z).sqrt();
            let (dx, dy, dz) = if len > 1e-4 {
                (n_x / len, n_y / len, n_z / len)
            } else {
                (1.0, 0.0, 0.0)
            };

            let ray = QicfVkRay {
                origin_x: 0.0, origin_y: 0.0, origin_z: 0.0,
                dir_x: dx, dir_y: dy, dir_z: dz,
                tmin: 0.0, tmax: 1000.0,
                token_id: nid as u32, query_id: 0,
            };

            // Setup expected high activation energy for relevant context, repulsion for mismatch
            let sig = QicfVkFeedbackSignal {
                query_id: 0,
                target_node_id: nid as u32,
                expected_energy: 1.0,
                actual_energy: 0.1,
            };

            let ray_bytes = unsafe {
                std::slice::from_raw_parts(&ray as *const _ as *const u8, std::mem::size_of::<QicfVkRay>())
            };
            let sig_bytes = unsafe {
                std::slice::from_raw_parts(&sig as *const _ as *const u8, std::mem::size_of::<QicfVkFeedbackSignal>())
            };

            // Pre-snapshot the node coordinates
            cow.snapshot_node(nid);

            // Execute backpropagation query on GPU
            if !vk.dispatch_backward(qicf.as_ptr(), ray_bytes, 1, sig_bytes, 1, 0.01) {
                eprintln!("  Step {step}: Vulkan backward dispatch failed, rolling back");
                cow.rollback();
                had_error = true;
                break;
            }

            // Read updated node coordinate and write to CoW transaction system
            let node_updated = qicf.get_node(nid);
            let coord_bytes = unsafe {
                std::slice::from_raw_parts(&node_updated.coord as *const _ as *const u8, std::mem::size_of::<ollasm_orchestrator::qicf_coord>())
            };

            if !cow.write_node_data(nid, coord_bytes) {
                eprintln!("  Step {step}: write_node_data(node {nid}) failed, rolling back");
                cow.rollback();
                had_error = true;
                break;
            }

            if !cow.verify_node(nid) {
                eprintln!("  Step {step}: verification(node {nid}) failed, rolling back");
                cow.rollback();
                had_error = true;
                break;
            }
        }

        if had_error {
            break;
        }

        if (step + 1) % 10 == 0 || step == steps - 1 {
            let snap_count = cow.active_snapshot_count();
            let committed_est = cow.committed_count();
            println!("  Step {}/{}: snapshots={}, committed={}",
                     step + 1, steps, snap_count, committed_est);
        }
    }

    // Persist changes to disk via CoW atomic append
    println!("Training complete ({} steps)", steps);
    if cow.commit_to_disk(&model_str) {
        println!("Model saved via CoW atomic commit to {}", model.display());
    } else {
        eprintln!("CoW commit_to_disk failed, falling back to full file write...");
        if qicf.write_to_file(&model_str) {
            println!("Model saved successfully via full write to {}", model.display());
        } else {
            eprintln!("Error: failed to save model to {}", model.display());
            std::process::exit(1);
        }
    }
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
            let domain = ollasm_orchestrator::domain_name(
                ollasm_orchestrator::domain_from_tag(b.tag_hash));
            print!("  [{}] name='{}' domain={}", i, name, domain);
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

    let vocab = Vocab::load_from_model(&model_str).unwrap_or_else(Vocab::new);

    let left_tokens = vocab.encode(left, 256);
    let right_tokens = vocab.encode(right, 256);
    let left_anchor = left_tokens.last().copied().unwrap_or(0);
    let right_anchor = right_tokens.first().copied().unwrap_or(0);

    exec.set_sandwich_anchors(left_anchor, right_anchor);
    let ok = exec.sandwich_generate(middle);
    if !ok {
        eprintln!("Sandwich generation failed (no overlapping glow nodes)");
        std::process::exit(1);
    }
    if let Some(output) = exec.get_sandwich_output() {
        let out_str = vocab.decode(&output);
        println!("Left anchor:  {}", left);
        println!("Right anchor: {}", right);
        println!("Middle tokens: {}", middle);
        println!("Generated:    {}", out_str);
    }
}

fn cmd_serve(model: Option<&std::path::Path>, host: &str, port: u16,
             chat_template: Option<&str>) {
    let model_path = model.map(|p| p.to_string_lossy().to_string());
    let grpc_port = port + 1;
    println!("Starting ollasm API server on http://{host}:{port}");
    println!("gRPC server on {host}:{grpc_port}");
    println!("Model: {}", model_path.as_deref().unwrap_or("(none)"));
    if let Some(tmpl) = chat_template {
        println!("Chat template: {tmpl}");
    }
    println!("Endpoints:");
    println!("  GET  /health");
    println!("  GET  /v1/models");
    println!("  POST /v1/chat/completions  (set stream=true for SSE)");
    println!("  gRPC ollasm.OllasmService at {host}:{grpc_port}");
    let config = ollasm_orchestrator::ServerConfig {
        model_path: model_path.clone(),
        chat_template: chat_template.map(|s| s.to_string()),
    };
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

fn cmd_tokenize(model: &std::path::Path, text: &str) {
    let model_str = model.to_string_lossy();
    let vocab = match Vocab::load_from_model(&model_str) {
        Some(v) => v,
        None => { eprintln!("Error: failed to load vocabulary from model"); std::process::exit(1); }
    };
    let tokens = vocab.encode(text, 2048);
    println!("Text: {text}");
    println!("Tokens ({}): {:?}", tokens.len(), tokens);
    let decoded = vocab.decode(&tokens);
    println!("Roundtrip: {decoded}");
}

fn cmd_chat(model: &std::path::Path, template: &str, max_tokens: u32, temperature: f32, threads: i32) {
    use std::io::{self, BufRead, Write};

    let model_str = model.to_string_lossy();
    let params = ollasm_orchestrator::SamplingParams {
        temperature,
        ..Default::default()
    };
    let mut gen = match ollasm_orchestrator::AutoregressiveGenerator::with_threads(&model_str, params, threads) {
        Ok(g) => g,
        Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
    };
    let chat_vocab = ollasm_orchestrator::Vocab::load_from_model(&model_str)
        .unwrap_or_else(|| {
            eprintln!("Warning: could not load vocab from model, using fallback");
            ollasm_orchestrator::Vocab::new()
        });
    let mut messages = Vec::new();
    messages.push(ChatMessage::new("system", &format!("You are a helpful assistant. Respond concisely.")));
    println!("Chat started (template: {template}, /bye to quit)");

    let stdin = io::stdin();
    loop {
        print!("\nYou: ");
        io::stdout().flush().ok();
        let mut input = String::new();
        match stdin.read_line(&mut input) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = input.trim();
        if trimmed == "/bye" {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        messages.push(ChatMessage::new("user", trimmed));
        let prompt = apply_template(template, &messages);
        messages.push(ChatMessage::new("assistant", ""));

        print!("Assistant: ");
        io::stdout().flush().ok();
        let mut response_bytes = Vec::new();
        let _ = gen.generate_streaming(&prompt, max_tokens, |token| {
            let token_str = chat_vocab.id_to_token(token);
            if token_str.starts_with("<0x") && token_str.ends_with('>') && token_str.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&token_str[3..5], 16) {
                    io::stdout().write_all(&[b]).ok();
                    response_bytes.push(b);
                    let _ = io::stdout().flush();
                    return true;
                }
            }
            io::stdout().write_all(token_str.as_bytes()).ok();
            response_bytes.extend_from_slice(token_str.as_bytes());
            let _ = io::stdout().flush();
            true
        });
        println!();
        let response = String::from_utf8_lossy(&response_bytes).into_owned();
        if let Some(last) = messages.last_mut() {
            last.content = response;
        }
    }
}

fn cmd_list_templates() {
    println!("Available chat templates:");
    for name in list_templates() {
        println!("  {name}");
    }
}

fn cmd_grammar_check(grammar: &std::path::Path) {
    let source = match std::fs::read_to_string(grammar) {
        Ok(s) => s,
        Err(e) => { eprintln!("Error reading {}: {e}", grammar.display()); std::process::exit(1); }
    };
    let mut g = Grammar::new();
    match g.parse(&source) {
        Ok(()) => println!("Grammar OK: {} parsed and compiled", grammar.display()),
        Err(e) => { eprintln!("Grammar error: {e}"); std::process::exit(1); }
    }
}
