# Skills

可复用的 Agent 技能。每个一级目录是一份 skill，入口为各自的 `SKILL.md`。

| Skill | 用途 |
|---|---|
| [karpathy-guidelines](karpathy-guidelines/SKILL.md) | 编码、审查与重构的行为准则 |
| [grill-me](grill-me/SKILL.md) | 通过持续追问打磨方案或设计 |
| [grill-with-docs](grill-with-docs/SKILL.md) | 在追问过程中同步产出 ADR 与术语表的方案打磨 |
| [pi-foreman](pi-foreman/SKILL.md) | 通过 pi-foreman MCP 工具编排远端 SSH / Docker 任务与跨环境协同 |

## 使用

直接把对应 `SKILL.md` 的路径提供给 Agent，或按宿主（pi / Codex / Claude Code 等）的 skill 加载方式注册。部分 skill 带有 `agents/openai.yaml`，供支持该格式的宿主读取角色配置。
