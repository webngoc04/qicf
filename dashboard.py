import http.server
import socketserver
import threading
import subprocess
import json
import time
import os
import sys
import urllib.request

PORT = 8080
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
OLLASM_BIN = os.path.join(WORKSPACE_DIR, "ollasm-core", "src", "orchestrator", "target", "release", "ollasm")
MODEL_PATH = os.path.join(WORKSPACE_DIR, "model.qicf")
CORPUS_PATH = os.path.join(WORKSPACE_DIR, "multilingual_corpus.txt")

# State management
training_status = {
    "running": False,
    "step": 0,
    "total_steps": 100,
    "snapshots": 0,
    "commits": 0,
    "status": "Idle",
    "logs": [],
    "languages": []
}

clients = []

# Multilingual Text Corpus Generator (FineWeb-Edu, Wikipedia, OpenAssistant, Local Code)
def prepare_multilingual_corpus():
    global training_status
    print("Preparing real multilingual corpus from Hugging Face APIs and local code...")
    texts = []
    
    # 1. Fetch Cognitive data from FineWeb-Edu (Paginated)
    for offset in [0, 100]:
        try:
            url = f"https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW/fineweb-edu&config=sample-10BT&split=train&offset={offset}&length=100"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode('utf-8', errors='replace'))
                for row in data['rows']:
                    texts.append(f"[Cognitive] {row['row']['text']}")
            print(f"  Loaded FineWeb-Edu (offset={offset}, 100 articles).")
        except Exception as e:
            print(f"  Warning: failed to fetch FineWeb-Edu (offset={offset}): {e}")
            break
        
    # 2. Fetch Linguistic data from Wikipedia (English, French, Spanish, Vietnamese)
    for lang in ["en", "fr", "es", "vi"]:
        try:
            url = f"https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.{lang}&split=train&offset=0&length=50"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode('utf-8', errors='replace'))
                for row in data['rows']:
                    texts.append(f"[Linguistic-{lang.upper()}] {row['row']['text']}")
            print(f"  Loaded 50 articles from wikimedia/wikipedia ({lang}).")
        except Exception as e:
            print(f"  Warning: failed to fetch Wikipedia ({lang}): {e}")

    # 3. Fetch Emotional data from OpenAssistant (Paginated)
    for offset in [0, 100]:
        try:
            url = f"https://datasets-server.huggingface.co/rows?dataset=OpenAssistant/oasst1&config=default&split=train&offset={offset}&length=100"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode('utf-8', errors='replace'))
                for row in data['rows']:
                    texts.append(f"[Emotional] {row['row']['text']}")
            print(f"  Loaded OpenAssistant/oasst1 (offset={offset}, 100 chat dialogues).")
        except Exception as e:
            print(f"  Warning: failed to fetch OpenAssistant (offset={offset}): {e}")
            break

    # 4. Fetch Code logic from local project files (C, Rust, Go)
    code_count = 0
    for root_dir, _, files in os.walk(os.path.join(WORKSPACE_DIR, "ollasm-core", "src")):
        for file in files:
            if file.endswith((".c", ".rs", ".go")):
                try:
                    with open(os.path.join(root_dir, file), "r", encoding="utf-8", errors="replace") as cf:
                        content = cf.read()
                        texts.append(f"[Code-{file.split('.')[-1].upper()}] {content}")
                        code_count += 1
                except Exception:
                    pass
    print(f"  Loaded {code_count} local source code files fully.")

    # Fallback if everything failed
    if not texts:
        print("  Warning: Internet fetch failed, generating offline multilingual backup corpus...")
        texts = [
            "[Cognitive] Mathematics is the study of numbers, shapes, and patterns.",
            "[Linguistic] En français, l'accord des adjectifs dépend du genre.",
            "[Emotional] ¡Qué alegría verte hoy! Tu sonrisa ilumina toda la habitación.",
            "[Code] fn main() { println!(\"Hello, World!\"); }"
        ]
        
    # Save to corpus
    with open(CORPUS_PATH, "w", encoding="utf-8", errors="replace") as f:
        f.write("\n".join(texts))
        
    training_status["languages"] = ["FineWeb-Edu (English)", "Wikipedia (EN, FR, ES, VI)", "OpenAssistant (Multilingual Chat)", "Local Code (C/Rust/Go)"]
    print(f"Saved real multilingual corpus to {CORPUS_PATH} ({len(texts)} entries, {os.path.getsize(CORPUS_PATH)} bytes).")

def run_training_loop():
    global training_status
    training_status["running"] = True
    training_status["step"] = 0
    training_status["snapshots"] = 0
    training_status["commits"] = 0
    training_status["status"] = "Training"
    training_status["logs"] = []
    
    # Check if executable exists
    if not os.path.exists(OLLASM_BIN):
        error_msg = f"Error: Compiled ollasm binary not found at {OLLASM_BIN}. Please compile it first."
        training_status["logs"].append(error_msg)
        training_status["status"] = "Failed"
        training_status["running"] = False
        broadcast_update()
        return

    # Start subprocess
    cmd = [OLLASM_BIN, "train", "--model", MODEL_PATH, "--data", CORPUS_PATH, "--steps", str(training_status["total_steps"])]
    log_line(f"Launching subprocess: {' '.join(cmd)}")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        for line in iter(process.stdout.readline, ""):
            line_str = line.strip()
            if not line_str:
                continue
            log_line(line_str)
            
            # Parse progress metrics from stdout:
            # E.g. "Step 10/100: snapshots=3, committed=3"
            if "Step" in line_str and "/" in line_str:
                try:
                    parts = line_str.split(":")
                    step_part = parts[0].replace("Step", "").strip()
                    current_step = int(step_part.split("/")[0])
                    training_status["step"] = current_step
                    
                    # Parse variables
                    vars_part = parts[1].strip()
                    for v in vars_part.split(","):
                        key_val = v.split("=")
                        if "snapshots" in key_val[0]:
                            training_status["snapshots"] = int(key_val[1])
                        elif "committed" in key_val[0]:
                            training_status["commits"] = int(key_val[1])
                except Exception as e:
                    pass
            
            broadcast_update()
            
        process.stdout.close()
        return_code = process.wait()
        
        if return_code == 0:
            training_status["status"] = "Success"
            log_line("Training completed successfully! CoW pointers committed.")
        else:
            training_status["status"] = "Failed"
            log_line(f"Training subprocess exited with code {return_code}")
            
    except Exception as e:
        training_status["status"] = "Failed"
        log_line(f"Exception during training: {str(e)}")
        
    training_status["running"] = False
    broadcast_update()

def log_line(msg):
    timestamp = time.strftime("[%H:%M:%S]")
    full_msg = f"{timestamp} {msg}"
    training_status["logs"].append(full_msg)
    print(full_msg)

def broadcast_update():
    global clients
    data = f"data: {json.dumps(training_status)}\n\n"
    active_clients = []
    for client in clients:
        try:
            client.wfile.write(data.encode('utf-8'))
            client.wfile.flush()
            active_clients.append(client)
        except Exception:
            # Connection closed
            pass
    clients = active_clients

class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        global clients
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode('utf-8'))
        elif self.path == '/events':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            clients.append(self)
            # Send initial state
            initial_data = f"data: {json.dumps(training_status)}\n\n"
            self.wfile.write(initial_data.encode('utf-8'))
            self.wfile.flush()
            # Keep connection alive
            while self in clients:
                time.sleep(1)
        elif self.path == '/start':
            if not training_status["running"]:
                threading.Thread(target=run_training_loop, daemon=True).start()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "Started"}).encode('utf-8'))
            else:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "Already running"}).encode('utf-8'))
        else:
            self.send_error(404, "File not found")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OLLASM Training Real-Time Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Outfit:wght@400;600;800&family=JetBrains+Mono&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0c10;
            --card-bg: rgba(25, 28, 36, 0.65);
            --border-color: rgba(255, 255, 255, 0.08);
            --accent-cyan: #66fcf1;
            --accent-green: #45f3ff;
            --text-primary: #ffffff;
            --text-secondary: #c5c6c7;
            --card-blur: 16px;
        }

        body {
            background-color: var(--bg-color);
            background-image: 
                radial-gradient(at 0% 0%, rgba(102, 252, 241, 0.08) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(69, 243, 255, 0.05) 0px, transparent 50%);
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            margin: 0;
            padding: 24px;
            min-height: 100vh;
            box-sizing: border-box;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 32px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 20px;
        }

        h1 {
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            font-size: 2.2rem;
            margin: 0;
            background: linear-gradient(90deg, #ffffff, var(--accent-cyan));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .subtitle {
            font-size: 0.95rem;
            color: var(--text-secondary);
            margin-top: 4px;
        }

        .btn-train {
            background: linear-gradient(135deg, #1f2833, #66fcf1);
            color: #0b0c10;
            border: none;
            padding: 12px 28px;
            font-size: 1rem;
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            box-shadow: 0 4px 15px rgba(102, 252, 241, 0.25);
            transition: all 0.3s ease;
        }

        .btn-train:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 252, 241, 0.4);
        }

        .btn-train:disabled {
            background: #1f2833;
            color: #454b54;
            box-shadow: none;
            cursor: not-allowed;
            transform: none;
        }

        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            margin-bottom: 24px;
        }

        @media (max-width: 900px) {
            .grid {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--card-bg);
            backdrop-filter: blur(var(--card-blur));
            -webkit-backdrop-filter: blur(var(--card-blur));
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        }

        .card-title {
            font-family: 'Outfit', sans-serif;
            font-size: 1.2rem;
            font-weight: 600;
            margin-top: 0;
            margin-bottom: 16px;
            color: var(--accent-cyan);
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 8px;
        }

        .stat-group {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
        }

        .stat-box {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }

        .stat-label {
            font-size: 0.85rem;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 8px;
        }

        .stat-value {
            font-size: 2rem;
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            color: #ffffff;
        }

        .badge {
            display: inline-block;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
        }

        .badge-idle { background: rgba(197, 198, 199, 0.15); color: var(--text-secondary); }
        .badge-running { background: rgba(102, 252, 241, 0.15); color: var(--accent-cyan); animation: pulse 1.5s infinite; }
        .badge-success { background: rgba(46, 204, 113, 0.15); color: #2ecc71; }
        .badge-failed { background: rgba(231, 76, 60, 0.15); color: #e74c3c; }

        @keyframes pulse {
            0% { opacity: 0.6; }
            50% { opacity: 1; }
            100% { opacity: 0.6; }
        }

        .progress-container {
            margin-top: 20px;
        }

        .progress-bar-bg {
            background: rgba(255, 255, 255, 0.05);
            height: 12px;
            border-radius: 6px;
            overflow: hidden;
            border: 1px solid var(--border-color);
        }

        .progress-bar-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, var(--accent-cyan), #45f3ff);
            border-radius: 6px;
            transition: width 0.3s ease;
        }

        .progress-text {
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
            font-size: 0.9rem;
            color: var(--text-secondary);
        }

        .lang-list {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
        }

        .lang-chip {
            background: rgba(102, 252, 241, 0.08);
            border: 1px solid rgba(102, 252, 241, 0.2);
            color: var(--accent-cyan);
            padding: 6px 12px;
            border-radius: 4px;
            font-size: 0.85rem;
        }

        .console-card {
            grid-column: span 2;
        }

        @media (max-width: 900px) {
            .console-card {
                grid-column: span 1;
            }
        }

        .console {
            background: #050608;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            height: 300px;
            overflow-y: auto;
            padding: 16px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
            color: #39ff14;
            box-shadow: inset 0 0 10px rgba(0, 0, 0, 0.8);
        }

        .console-line {
            margin-bottom: 6px;
            white-space: pre-wrap;
            line-height: 1.4;
        }

        .cpu-badge {
            background: rgba(230, 126, 34, 0.15);
            color: #e67e22;
            border: 1px solid rgba(230, 126, 34, 0.3);
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 0.8rem;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-weight: 600;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div>
                <h1>OLLASM Real-Time Training Console</h1>
                <div class="subtitle">CPU-Only Pentium Mode &bull; Zero Modifications</div>
            </div>
            <div>
                <button id="btn-start" class="btn-train" onclick="startTraining()">Start Training Loop</button>
            </div>
        </header>

        <div class="grid">
            <div class="card">
                <div class="card-title">Training Status</div>
                <div class="stat-group">
                    <div class="stat-box" style="grid-column: span 2;">
                        <div class="stat-label">Current State</div>
                        <span id="badge-status" class="badge badge-idle">Idle</span>
                    </div>
                    <div class="stat-box">
                        <div class="stat-label">Active Snapshots (CoW)</div>
                        <div id="stat-snapshots" class="stat-value">0</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-label">Committed Nodes</div>
                        <div id="stat-commits" class="stat-value">0</div>
                    </div>
                </div>

                <div class="progress-container">
                    <div class="progress-bar-bg">
                        <div id="progress-bar" class="progress-bar-fill"></div>
                    </div>
                    <div class="progress-text">
                        <span id="progress-label">Step 0 / 100</span>
                        <span id="progress-percent">0%</span>
                    </div>
                </div>
            </div>

            <div class="card">
                <div class="card-title">Hardware & Corpus Specifications</div>
                
                <div style="margin-bottom: 16px;">
                    <div class="stat-label" style="margin-bottom: 8px;">Active CPU Dispatch Instruction Target</div>
                    <span class="cpu-badge">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect><line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line><line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line><line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="15" x2="23" y2="15"></line><line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="15" x2="4" y2="15"></line></svg>
                        Pentium SSE Baseline Vectorization
                    </span>
                </div>

                <div>
                    <div class="stat-label" style="margin-bottom: 4px;">Loaded Multilingual Corpora</div>
                    <div id="lang-list" class="lang-list">
                        <!-- Languages will load here -->
                    </div>
                </div>

                <div style="margin-top: 20px; font-size: 0.85rem; color: var(--text-secondary); line-height: 1.5;">
                    💡 <strong>CoW Protocol:</strong> Updated weight regions are written to the end of the file, keeping the B-Tree root pointer intact. Flipping pointers atomically only on successful checksum confirmation prevents model bricking on sudden SSH / execution dropouts.
                </div>
            </div>

            <div class="card console-card">
                <div class="card-title">Real-Time Execution Logs</div>
                <div id="console" class="console">
                    <div class="console-line">Waiting for training to start...</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const statusBadge = document.getElementById("badge-status");
        const statSnapshots = document.getElementById("stat-snapshots");
        const statCommits = document.getElementById("stat-commits");
        const progressBar = document.getElementById("progress-bar");
        const progressLabel = document.getElementById("progress-label");
        const progressPercent = document.getElementById("progress-percent");
        const consoleEl = document.getElementById("console");
        const langList = document.getElementById("lang-list");
        const btnStart = document.getElementById("btn-start");

        // Server-Sent Events source setup
        const evtSource = new EventSource("/events");

        evtSource.onmessage = function(event) {
            const data = JSON.parse(event.data);
            
            // Status Update
            statusBadge.innerText = data.status;
            statusBadge.className = "badge";
            if (data.status === "Idle") statusBadge.classList.add("badge-idle");
            else if (data.status === "Training") statusBadge.classList.add("badge-running");
            else if (data.status === "Success") statusBadge.classList.add("badge-success");
            else if (data.status === "Failed") statusBadge.classList.add("badge-failed");

            // Button state
            btnStart.disabled = data.running;

            // Stats
            statSnapshots.innerText = data.snapshots;
            statCommits.innerText = data.commits;

            // Progress bar
            const percent = data.total_steps > 0 ? Math.round((data.step / data.total_steps) * 100) : 0;
            progressBar.style.width = percent + "%";
            progressPercent.innerText = percent + "%";
            progressLabel.innerText = "Step " + data.step + " / " + data.total_steps;

            // Languages
            langList.innerHTML = "";
            if (data.languages.length > 0) {
                data.languages.forEach(l => {
                    const chip = document.createElement("span");
                    chip.className = "lang-chip";
                    chip.innerText = l;
                    langList.appendChild(chip);
                });
            } else {
                langList.innerHTML = '<span style="color: var(--text-secondary); font-size:0.85rem">Waiting for languages...</span>';
            }

            // Console output
            if (data.logs.length > 0) {
                consoleEl.innerHTML = "";
                data.logs.forEach(log => {
                    const line = document.createElement("div");
                    line.className = "console-line";
                    line.innerText = log;
                    consoleEl.appendChild(line);
                });
                // Auto scroll console
                consoleEl.scrollTop = consoleEl.scrollHeight;
            }
        };

        function startTraining() {
            fetch('/start')
                .then(response => response.json())
                .then(data => {
                    console.log("Subprocess triggered:", data);
                })
                .catch(err => {
                    console.error("Failed to start training:", err);
                });
        }
    </script>
</body>
</html>
"""

class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True

if __name__ == '__main__':
    prepare_multilingual_corpus()
    
    server = ThreadedHTTPServer(("0.0.0.0", PORT), DashboardHandler)
    print(f"============================================================")
    print(f"OLLASM Real-time Dashboard is starting on Port {PORT}")
    print(f"Access it at: http://localhost:{PORT}")
    print(f"============================================================")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web server...")
        server.shutdown()
        sys.exit(0)
