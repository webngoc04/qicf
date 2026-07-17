use axum::{
    extract::State,
    http::StatusCode,
    response::{sse::Event, Json, Sse},
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::sync::Arc;

#[derive(Clone)]
pub struct ServerConfig {
    pub model_path: Option<String>,
}

#[derive(Clone)]
struct AppState {
    config: Arc<ServerConfig>,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    stream: Option<bool>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
}

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(Serialize)]
struct Choice {
    index: u32,
    message: ChatMessage,
    finish_reason: String,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    object: String,
    created: u64,
    owned_by: String,
}

#[derive(Serialize)]
struct ListModelsResponse {
    object: String,
    data: Vec<ModelInfo>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: String,
    version: String,
    model: String,
}

fn create_prompt(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_inference(model_path: &str, prompt: &str, max_tokens: u32) -> Result<String, String> {
    let qicf = crate::QicfContext::load(model_path)
        .map_err(|e| format!("load qicf: {e}"))?;
    let exec = crate::QicfExecContext::new(model_path)
        .map_err(|e| format!("exec init: {e}"))?;

    for bid in 0..qicf.block_count() {
        exec.activate_shard(bid);
    }

    let tokens: Vec<i32> = prompt.bytes().map(|b| b as i32).collect();
    let token_count = tokens.len().min(2048);
    exec.decode_prompt(&tokens[..token_count]);
    exec.run();
    let shards = exec.active_shard_count();

    let mut output = String::new();
    let ncnt = qicf.total_nodes();
    for i in 0..ncnt.min(3) {
        if let Some(data) = exec.get_node_data(i) {
            let info = qicf.get_node(i);
            output.push_str(&format!("\nNode[{}] {}B csum=0x{:x} data=[", i, data.len(), info.checksum));
            for &b in data.iter().take(8) {
                output.push_str(&format!("{:02x} ", b));
            }
            output.push_str("]");
        }
    }
    if output.is_empty() {
        output = format!("\nProcessed {} tokens across {shards} shards", token_count);
    }
    Ok(output)
}

async fn health(State(st): State<AppState>) -> Json<HealthResponse> {
    let model = st.config.model_path.clone().unwrap_or_else(|| "none".into());
    Json(HealthResponse {
        status: "ok".into(),
        version: "0.1.0".into(),
        model,
    })
}

async fn list_models(State(st): State<AppState>) -> Json<ListModelsResponse> {
    let default_id = st.config.model_path.as_ref()
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("ollasm-default")
        .to_string();

    Json(ListModelsResponse {
        object: "list".into(),
        data: vec![ModelInfo {
            id: default_id,
            object: "model".into(),
            created: 0,
            owned_by: "ollasm-core".into(),
        }],
    })
}

async fn chat_completion(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, StatusCode> {
    let prompt = create_prompt(&req.messages);
    let token_count = prompt.len() as u32;
    let max_tokens = req.max_tokens.unwrap_or(256);

    let reply = match &st.config.model_path {
        Some(path) => run_inference(path, &prompt, max_tokens)
            .unwrap_or_else(|e| format!("[ollasm error: {e}]")),
        None => "[ollasm] No model loaded. Start server with --model <path>".into(),
    };

    Ok(Json(ChatResponse {
        id: format!("chatcmpl-{:x}", rand_id()),
        object: "chat.completion".into(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        model: req.model.unwrap_or_else(|| "ollasm-default".into()),
        choices: vec![Choice {
            index: 0,
            message: ChatMessage { role: "assistant".into(), content: reply },
            finish_reason: "stop".into(),
        }],
        usage: Usage {
            prompt_tokens: token_count,
            completion_tokens: 1,
            total_tokens: token_count + 1,
        },
    }))
}

async fn chat_completion_stream(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>>, StatusCode> {
    let prompt = create_prompt(&req.messages);
    let max_tokens = req.max_tokens.unwrap_or(256);
    let model_path = st.config.model_path.clone();

    let reply = match &model_path {
        Some(path) => run_inference(path, &prompt, max_tokens)
            .unwrap_or_else(|e| format!("[ollasm error: {e}]")),
        None => "[ollasm] No model loaded".into(),
    };

    let stream = async_stream::stream! {
        let chunk1 = format!(
            r#"{{"id":"chatcmpl-{:x}","object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{"role":"assistant","content":{}}}}},"finish_reason":null}}]}}"#,
            rand_id(), serde_json::to_string(&reply).unwrap_or_default()
        );
        yield Ok(Event::default().data(chunk1));

        let final_chunk = format!(
            r#"{{"id":"chatcmpl-{:x}","object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}]}}"#,
            rand_id()
        );
        yield Ok(Event::default().data(final_chunk));
    };

    Ok(Sse::new(stream))
}

fn rand_id() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::time::SystemTime::now().hash(&mut hasher);
    hasher.finish()
}

pub async fn start_server(config: ServerConfig) {
    let state = AppState { config: Arc::new(config) };

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completion))
        .route("/v1/chat/completions-stream", post(chat_completion_stream))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state);

    let addr = "0.0.0.0:8080";
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind");
    axum::serve(listener, app)
        .await
        .expect("Server error");
}
