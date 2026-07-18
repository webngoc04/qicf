# QICF Spec Part 21: Chat Template System

This document specifies the chat template system in **ollasm** for formatting multi-turn conversations into model-compatible prompts.

## 1. Built-in Templates

| Name | BOS | EOS | Model |
|---|---|---|---|
| llama3 | `<\|begin_of_text\|>` | `<\|eot_id\|>` | LLaMA 3/3.1 |
| chatml | — | `<\|im_end\|>` | Qwen, Yi, many others |
| mistral | `<s>` | `</s>` | Mistral, Mixtral |
| vicuna | — | `</s>` | Vicuna |
| phi3 | `<s>` | `<\|end\|>` | Phi-3 |
| gemma | — | `<end_of_turn>` | Gemma |
| deepseek | — | `<｜end▁of▁sentence｜>` | DeepSeek |
| qwen | `<\|im_start\|>` | `<\|im_end\|>` | Qwen 2 |
| llama2 | `<s>` | `</s>` | LLaMA 2 |

## 2. Template Variables

Templates support these placeholders:
- `{{ bos }}` / `{{ eos }}` — special tokens
- `{{ role }}` — message role (user/assistant/system)
- `{{ content }}` — message content
- `{{ system }}` — system message
- `{{#each messages}}...{{/each}}` — iterate over messages

## 3. Configuration

- **CLI**: `ollasm serve --model <path> --chat-template llama3`
- **Interactive**: `ollasm chat --model <path> --template mistral`
- **Programmatic**: `ollasm_orchestrator::apply_template("chatml", &messages)`

## 4. Adding Custom Templates

Custom templates can be created using `ChatTemplate`:
```rust
let tmpl = ChatTemplate::new(
    "{{ bos }}{{ system }}\n{{#each messages}}{{ role }}: {{ content }}\n{{/each}}",
    "<s>", "</s>", true,
);
let prompt = tmpl.apply(&messages);
```

## 5. Implementation

- Rust-only module: `ollasm-core/src/orchestrator/src/chat_template.rs`.
- 9 built-in templates with room for expansion.
- Server uses `--chat-template` flag to enable template formatting for OpenAI-compatible chat completions.
