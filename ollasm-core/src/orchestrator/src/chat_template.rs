use std::collections::HashMap;

#[derive(Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: content.to_string(),
        }
    }
}

#[derive(Clone)]
pub struct BuiltinTemplate {
    pub name: &'static str,
    pub template: &'static str,
    pub bos: &'static str,
    pub eos: &'static str,
    pub add_bos: bool,
}

pub static BUILTIN_TEMPLATES: &[BuiltinTemplate] = &[
    BuiltinTemplate {
        name: "llama3",
        template: "{{ bos }}{{ messages|system|user|assistant|stop }}",
        bos: "<|begin_of_text|>",
        eos: "<|eot_id|>",
        add_bos: true,
    },
    BuiltinTemplate {
        name: "chatml",
        template: "{{ bos }}<|im_start|>system\n{{ system }}<|im_end|>\n{{#each messages}}<|im_start|>{{ role }}\n{{ content }}<|im_end|>\n{{/each}}<|im_start|>assistant\n",
        bos: "",
        eos: "<|im_end|>",
        add_bos: false,
    },
    BuiltinTemplate {
        name: "mistral",
        template: "{{ bos }}[INST] {{ system }}{{#each messages}}{{#if .system}} {{ .content }}{{/if}}{{#if .user}} {{ .content }} [/INST]{{/if}}{{#if .assistant}} {{ .content }}</s>[INST] {{/if}}{{/each}}",
        bos: "<s>",
        eos: "</s>",
        add_bos: true,
    },
    BuiltinTemplate {
        name: "vicuna",
        template: "{{ bos }}USER: {{#each messages}}{{#if .user}}{{ .content }}{{/if}}{{/each}} ASSISTANT:",
        bos: "",
        eos: "</s>",
        add_bos: false,
    },
    BuiltinTemplate {
        name: "phi3",
        template: "{{ bos }}<|system|>\n{{ system }}<|end|>\n{{#each messages}}<|{{ role }}|>\n{{ content }}<|end|>\n{{/each}}<|assistant|>\n",
        bos: "<s>",
        eos: "<|end|>",
        add_bos: true,
    },
    BuiltinTemplate {
        name: "gemma",
        template: "{{ bos }}{{#each messages}}<start_of_turn>{{ role }}\n{{ content }}<end_of_turn>\n{{/each}}<start_of_turn>model\n",
        bos: "",
        eos: "<end_of_turn>",
        add_bos: false,
    },
    BuiltinTemplate {
        name: "deepseek",
        template: "{{ bos }}<｜begin▁of▁sentence｜>{{ system }}\n\n{{#each messages}}{{#if .user}}User: {{ .content }}\n\nAssistant: {{/if}}{{#if .assistant}}{{ .content }}<｜end▁of▁sentence｜>{{/if}}{{/each}}",
        bos: "",
        eos: "<｜end▁of▁sentence｜>",
        add_bos: false,
    },
    BuiltinTemplate {
        name: "qwen",
        template: "{{ bos }}<|im_start|>system\n{{ system }}<|im_end|>\n{{#each messages}}<|im_start|>{{ role }}\n{{ content }}<|im_end|>\n{{/each}}<|im_start|>assistant\n",
        bos: "<|im_start|>",
        eos: "<|im_end|>",
        add_bos: true,
    },
    BuiltinTemplate {
        name: "llama2",
        template: "{{ bos }}{{ system }} [INST] {{#each messages}}{{#if .user}}{{ .content }} [/INST]{{/if}}{{#if .assistant}} {{ .content }} </s><s>[INST] {{/if}}{{/each}}",
        bos: "<s>",
        eos: "</s>",
        add_bos: true,
    },
];

pub fn find_builtin_template(name: &str) -> Option<&'static BuiltinTemplate> {
    BUILTIN_TEMPLATES.iter().find(|t| t.name == name)
}

pub fn list_templates() -> Vec<&'static str> {
    BUILTIN_TEMPLATES.iter().map(|t| t.name).collect()
}

fn apply_builtin_template(
    tmpl: &BuiltinTemplate, messages: &[ChatMessage],
) -> String {
    let mut out = String::new();
    if tmpl.add_bos && !tmpl.bos.is_empty() {
        out.push_str(tmpl.bos);
    }
    for msg in messages {
        let mut processed = false;
        if msg.role == "system" && tmpl.template.contains("{{ system }}") {
            if let Some(pos) = tmpl.template.find("{{ system }}") {
                if pos > 0 {
                    let prefix = &tmpl.template[..pos];
                    let rest = &tmpl.template[pos + 11..];
                    out.push_str(
                        &prefix
                            .replace("{{ bos }}", tmpl.bos)
                            .replace("{{#each messages}}", "")
                            .replace("{{/each}}", "")
                    );
                    out.push_str(&msg.content);
                    if let Some(done_pos) = rest.find("{{/each}}") {
                        let mid = &rest[..done_pos];
                        out.push_str(
                            &mid
                                .replace("{{ role }}", &msg.role)
                                .replace("{{ content }}", &msg.content)
                                .replace("{{ bos }}", tmpl.bos)
                        );
                    }
                    processed = true;
                }
            }
        }
        if !processed {
            if tmpl.template.contains("{{ role }}") {
                let mut msg_tmpl = tmpl.template
                    .replace("{{ bos }}", tmpl.bos)
                    .replace("{{ system }}", "");
                msg_tmpl = msg_tmpl
                    .replace("{{ role }}", &msg.role)
                    .replace("{{ content }}", &msg.content);
                if let Some(each_start) = msg_tmpl.find("{{#each messages}}") {
                    let after_each = &msg_tmpl[each_start + 18..];
                    if let Some(each_end) = after_each.find("{{/each}}") {
                        let body = &after_each[..each_end];
                        out.push_str(body);
                    }
                } else {
                    let raw = msg_tmpl
                        .replace("{{#each messages}}", "")
                        .replace("{{/each}}", "");
                    out.push_str(&raw);
                }
            } else {
                match msg.role.as_str() {
                    "user" => {
                        out.push_str(&format!("{}: {}\n", msg.role, msg.content));
                    }
                    "assistant" => {
                        out.push_str(&format!("{}: {}\n", msg.role, msg.content));
                    }
                    "system" => {
                        out.push_str(&format!("{}\n", msg.content));
                    }
                    _ => {
                        out.push_str(&format!("{}: {}\n", msg.role, msg.content));
                    }
                }
            }
        }
    }
    out
}

pub fn apply_template(
    template_name: &str, messages: &[ChatMessage],
) -> String {
    if let Some(bt) = find_builtin_template(template_name) {
        apply_builtin_template(bt, messages)
    } else {
        let mut out = String::new();
        for msg in messages {
            out.push_str(&format!("{}: {}\n", msg.role, msg.content));
        }
        out.push_str("assistant: ");
        out
    }
}

pub fn apply_custom_template(
    template: &str, messages: &[ChatMessage], bos: &str, eos: &str,
) -> String {
    let mut out = String::new();
    let processed = template
        .replace("{{ bos }}", bos)
        .replace("{{ eos }}", eos);

    if processed.contains("{{#each messages}}") {
        let before = &processed[..processed.find("{{#each messages}}").unwrap_or(0)];
        let after_start = processed.find("{{#each messages}}").unwrap_or(0) + 18;
        let body_end = processed[after_start..]
            .find("{{/each}}")
            .map(|p| after_start + p)
            .unwrap_or(processed.len());
        let body = &processed[after_start..body_end];
        out.push_str(before);

        for msg in messages {
            let msg_str = body
                .replace("{{ role }}", &msg.role)
                .replace("{{ content }}", &msg.content)
                .replace("{{ system }}", "");
            out.push_str(&msg_str);
        }
        if body_end + 9 < processed.len() {
            out.push_str(&processed[body_end + 9..]);
        }
    } else {
        out.push_str(&processed);
    }
    out
}

pub struct ChatTemplate {
    pub template: String,
    pub bos: String,
    pub eos: String,
    pub add_bos: bool,
}

impl ChatTemplate {
    pub fn new(
        template: &str, bos: &str, eos: &str, add_bos: bool,
    ) -> Self {
        Self {
            template: template.to_string(),
            bos: bos.to_string(),
            eos: eos.to_string(),
            add_bos,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        find_builtin_template(name).map(|bt| Self {
            template: bt.template.to_string(),
            bos: bt.bos.to_string(),
            eos: bt.eos.to_string(),
            add_bos: bt.add_bos,
        })
    }

    pub fn apply(&self, messages: &[ChatMessage]) -> String {
        apply_custom_template(&self.template, messages, &self.bos, &self.eos)
    }
}
