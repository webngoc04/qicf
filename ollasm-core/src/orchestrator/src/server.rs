use axum::{
    extract::State,
    http::StatusCode,
    response::{Json, Sse},
    routing::{get, post},
    Router,
};
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone)]
pub struct ServerConfig {
    pub model_path: Option<String>,
    pub chat_template: Option<String>,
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
    top_k: Option<u32>,
    top_p: Option<f32>,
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

fn create_prompt(messages: &[ChatMessage], tmpl: &Option<String>) -> String {
    let ct_messages: Vec<crate::ChatMessage> = messages.iter()
        .map(|m| crate::ChatMessage::new(&m.role, &m.content))
        .collect();
    if let Some(name) = tmpl {
        crate::apply_template(name, &ct_messages)
    } else {
        ct_messages.iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn run_inference(model_path: &str, prompt: &str, max_tokens: u32,
                 temperature: f32, top_k: u32, top_p: f32) -> Result<String, String> {
    let params = crate::SamplingParams { temperature, top_k, top_p, ..Default::default() };
    let mut gen = crate::AutoregressiveGenerator::new(model_path, params)?;
    let tokens = gen.generate(prompt, max_tokens)?;
    let output: String = tokens.iter().map(|&t| std::char::from_u32(t as u32).unwrap_or('?')).collect();
    if output.is_empty() {
        Ok("[no tokens generated]".into())
    } else {
        Ok(output)
    }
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
    if req.stream.unwrap_or(false) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let prompt = create_prompt(&req.messages, &st.config.chat_template);
    let token_count = prompt.len() as u32;
    let max_tokens = req.max_tokens.unwrap_or(256);
    let temperature = req.temperature.unwrap_or(0.8);
    let top_k = req.top_k.unwrap_or(40);
    let top_p = req.top_p.unwrap_or(0.9);

    let reply = match &st.config.model_path {
        Some(path) => run_inference(path, &prompt, max_tokens, temperature, top_k, top_p)
            .unwrap_or_else(|e| format!("[ollasm error: {e}]")),
        None => "[ollasm] No model loaded. Start server with --model <path>".into(),
    };

    let completion_tokens = reply.len() as u32;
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
            completion_tokens,
            total_tokens: token_count + completion_tokens,
        },
    }))
}

async fn chat_completion_stream(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Sse<impl Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>> {
    use axum::response::sse::Event;
    use tokio::sync::mpsc;

    let (tx, rx) = mpsc::channel::<Result<Event, std::convert::Infallible>>(100);

    let model_path = st.config.model_path.clone();
    let chat_template = st.config.chat_template.clone();
    let prompt = create_prompt(&req.messages, &chat_template);
    let max_tokens = req.max_tokens.unwrap_or(256);
    let temperature = req.temperature.unwrap_or(0.8);
    let top_k = req.top_k.unwrap_or(40);
    let top_p = req.top_p.unwrap_or(0.9);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let model = req.model.unwrap_or_else(|| "ollasm-default".into());

    tokio::spawn(async move {
        let params = crate::SamplingParams { temperature, top_k, top_p, ..Default::default() };
        let mut gen = match crate::AutoregressiveGenerator::new(
            &model_path.unwrap_or_default(), params) {
            Ok(g) => g,
            Err(e) => {
                let chunk = serde_json::json!({
                    "id": format!("chatcmpl-{:x}", rand_id()),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": format!("[ollasm error: {e}]")}, "finish_reason": "stop"}]
                });
                let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };

        let _ = gen.generate_streaming(&prompt, max_tokens, |token| {
            let c = std::char::from_u32(token as u32).unwrap_or('?');
            let chunk = serde_json::json!({
                "id": format!("chatcmpl-{:x}", rand_id()),
                "object": "chat.completion.chunk",
                "created": created,
                "model": &model,
                "choices": [{"index": 0, "delta": {"content": c.to_string()}, "finish_reason": null}]
            });
            let ok = tx.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_ok();
            ok
        });

        let done = serde_json::json!({
            "id": format!("chatcmpl-{:x}", rand_id()),
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        });
        let _ = tx.send(Ok(Event::default().data(done.to_string()))).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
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
        .route("/v1/chat/completions/stream", post(chat_completion_stream))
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
