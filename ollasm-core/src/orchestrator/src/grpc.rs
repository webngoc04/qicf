use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::mpsc;
use tonic::{Request, Response, Status, Streaming};
use futures::Stream;

pub mod ollasm_proto {
    tonic::include_proto!("ollasm");
}

use ollasm_proto::{
    ollasm_service_server::{OllasmService, OllasmServiceServer},
    ChatRequest, ChatResponse, TrainRequest, TrainEvent,
    GlowRequest, GlowEvent,
};

use crate::{QicfContext, QicfExecContext, QicfCowTrainingContext};

type ResponseStream = Pin<Box<dyn Stream<Item = Result<ChatResponse, Status>> + Send>>;
type TrainStream = Pin<Box<dyn Stream<Item = Result<TrainEvent, Status>> + Send>>;
type GlowStream = Pin<Box<dyn Stream<Item = Result<GlowEvent, Status>> + Send>>;

#[derive(Clone)]
pub struct OllasmServiceImpl {
    pub model_path: Option<String>,
}

#[tonic::async_trait]
impl OllasmService for OllasmServiceImpl {
    type ChatCompletionStream = ResponseStream;
    type TrainStreamStream = TrainStream;
    type GlowVisualizeStream = GlowStream;

    async fn chat_completion(
        &self,
        request: Request<ChatRequest>,
    ) -> Result<Response<Self::ChatCompletionStream>, Status> {
        let req = request.into_inner();
        let model_path = self.model_path.clone()
            .ok_or_else(|| Status::unavailable("No model loaded"))?;

        let (tx, rx) = mpsc::channel(128);

        tokio::spawn(async move {
            let qicf = match QicfContext::load(&model_path) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(format!("load: {e}")))).await;
                    return;
                }
            };
            let exec = match QicfExecContext::new(&model_path) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(format!("exec: {e}")))).await;
                    return;
                }
            };
            for bid in 0..qicf.block_count() {
                exec.activate_shard(bid);
            }

            let tokens: Vec<i32> = req.prompt.bytes().map(|b| b as i32).collect();
            exec.decode_prompt(&tokens);
            exec.run();

            let ncnt = qicf.total_nodes();
            for i in 0..ncnt.min(64) {
                if let Some(data) = exec.get_node_data(i) {
                    if data.is_empty() { continue; }
                    let preview = data[0].to_string();
                    let resp = ChatResponse {
                        token: format!("Node[{}]:{}", i, preview),
                        index: i as u32,
                        finished: false,
                    };
                    if tx.send(Ok(resp)).await.is_err() { break; }
                }
            }
            let _ = tx.send(Ok(ChatResponse {
                token: String::new(), index: 0, finished: true,
            })).await;
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream) as Self::ChatCompletionStream))
    }

    async fn train_stream(
        &self,
        request: Request<TrainRequest>,
    ) -> Result<Response<Self::TrainStreamStream>, Status> {
        let req = request.into_inner();
        let model_path = self.model_path.clone()
            .ok_or_else(|| Status::unavailable("No model loaded"))?;

        let (tx, rx) = mpsc::channel(128);

        tokio::spawn(async move {
            let qicf = match QicfContext::load(&model_path) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(format!("load: {e}")))).await;
                    return;
                }
            };
            let cow = match QicfCowTrainingContext::new(&qicf) {
                Some(c) => c,
                None => {
                    let _ = tx.send(Err(Status::internal("CoW init failed"))).await;
                    return;
                }
            };

            let node_count = qicf.total_nodes() as usize;
            let block_count = qicf.block_count();
            let corpus_text = String::from_utf8_lossy(&req.data).to_string();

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

            // Snapshot all nodes once before training
            for nid in 0..node_count as u64 {
                cow.snapshot_node(nid);
            }

            for step in 0..req.steps {

                let mut had_error = false;
                for node_id in 0..node_count {
                    let n = qicf.get_node(node_id as u64);
                    let mut domain = "cognitive";
                    for b_idx in 0..block_count {
                        let b = qicf.get_block(b_idx);
                        if n.coord.x >= b.min_coord.x && n.coord.x <= b.max_coord.x &&
                           n.coord.y >= b.min_coord.y && n.coord.y <= b.max_coord.y &&
                           n.coord.z >= b.min_coord.z && n.coord.z <= b.max_coord.z {
                            let d_id = crate::domain_from_tag(b.tag_hash);
                            domain = match d_id {
                                crate::DOMAIN_LINGUISTIC => "linguistic",
                                crate::DOMAIN_COGNITIVE => "cognitive",
                                crate::DOMAIN_EMOTIONAL => "emotional",
                                _ => "cognitive",
                            };
                            break;
                        }
                    }

                    let lines = match domain {
                        "cognitive" => &cognitive,
                        "linguistic" => &linguistic,
                        "emotional" => &emotional,
                        _ => &cognitive,
                    };

                    if lines.is_empty() {
                        continue;
                    }

                    let offset = (step as usize + node_id) % lines.len().max(1);
                    let chunk: Vec<&str> = lines.iter()
                        .cycle().skip(offset).take(3).copied().collect();
                    if chunk.is_empty() { continue; }
                    let train_bytes = chunk.join("\n").into_bytes();

                    if !cow.write_node_data(node_id as u64, &train_bytes) {
                        cow.rollback();
                        let _ = tx.send(Ok(TrainEvent {
                            step, snapshots: 0, committed: 0, status: "rollback".into(),
                        })).await;
                        had_error = true;
                        break;
                    }
                    if !cow.verify_node(node_id as u64) {
                        cow.rollback();
                        let _ = tx.send(Ok(TrainEvent {
                            step, snapshots: 0, committed: 0, status: "verify_failed".into(),
                        })).await;
                        had_error = true;
                        break;
                    }
                }
                if had_error { break; }

                let event = TrainEvent {
                    step: step + 1,
                    snapshots: cow.active_snapshot_count() as u64,
                    committed: cow.committed_count(),
                    status: "ok".into(),
                };
                if tx.send(Ok(event)).await.is_err() { break; }
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream) as Self::TrainStreamStream))
    }

    async fn glow_visualize(
        &self,
        request: Request<GlowRequest>,
    ) -> Result<Response<Self::GlowVisualizeStream>, Status> {
        let req = request.into_inner();
        let model_path = self.model_path.clone()
            .ok_or_else(|| Status::unavailable("No model loaded"))?;

        let (tx, rx) = mpsc::channel(128);

        tokio::spawn(async move {
            let qicf = match QicfContext::load(&model_path) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(format!("load: {e}")))).await;
                    return;
                }
            };
            let exec = match QicfExecContext::new(&model_path) {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(Status::internal(format!("exec: {e}")))).await;
                    return;
                }
            };
            for bid in 0..qicf.block_count() {
                exec.activate_shard(bid);
            }

            let ncnt = qicf.total_nodes();
            for i in 0..ncnt.min(256) {
                let info = qicf.get_node(i);
                let event = GlowEvent {
                    node_id: i,
                    coord_x: info.coord.x,
                    coord_y: info.coord.y,
                    coord_z: info.coord.z,
                    glow_intensity: 0.5,
                    block_name: String::new(),
                };
                if tx.send(Ok(event)).await.is_err() { break; }
            }
        });

        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream) as Self::GlowVisualizeStream))
    }
}

pub async fn start_grpc_server(
    model_path: Option<String>,
    addr: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let addr: std::net::SocketAddr = addr.parse()?;
    let service = OllasmServiceImpl { model_path };

    println!("gRPC server starting on {addr}");
    tonic::transport::Server::builder()
        .add_service(OllasmServiceServer::new(service))
        .serve(addr)
        .await?;

    Ok(())
}
