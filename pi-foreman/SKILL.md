---
name: pi-foreman
description: Orchestrate remote SSH/Docker tasks (or cross-env intercom workflows) through pi-foreman MCP tools (foreman_envs/run/send/wait/inspect/read). Do NOT use for ordinary local repo tasks — handle local work directly with local pi/tools. Triggers: /ship, "implement in <env>", "让 foreman 做", "发到容器里做".
---

# pi-foreman（远端 / 跨环境编排）

你负责拆需求、定方案、审阅仲裁、开 PR；远端/容器代码由 `pi-foreman` 执行者完成。**本机常规任务直接用本地 `pi` / 本地工具，不要绕 `foreman`。**

## 1. 路由与规划
1. 不确定环境时先调 `foreman_envs()`（注意 `readOnly` 与 `workspaces[].role`）。
2. **小任务**（≤2 文件、无公共接口变更、或用户要求直接做）→ `foreman_run(..., mode="execute")`。
3. **中大型任务** → `foreman_run(..., mode="plan")`（物理锁定 `write/edit`）→ 拿到 `plan` 后交给 `@gpt-5:codex` 按「阻断 / 建议 / 可忽略」审阅 → 有阻断项则 `foreman_send(F, 修订意见)`（不传 `mode` 保持锁定）→ 确认后再 `foreman_send(F, "开始实现", mode="execute")` 解锁实现。
4. 同仓库并发修改传 `worktree: true`。

## 2. 执行与等待循环
- `running` → 循环 `foreman_wait`（不要重复 `foreman_run`；重试用同一个 `requestId`）。
- `needs_decision` → 把 `decision.question` 与 `options` 原样转问用户，回填 `foreman_send`。
- `needs_mentor` → **不打扰用户**，自己用 `foreman_inspect` / `foreman_read` 或请 Codex 诊断后 `foreman_send` 指导。
- `failed` / `aborted` → 按 `errorReason` 续跑或汇报。

## 3. 执行者内置协同能力（按需在 task 中指派）
- **临时并行子任务**：让执行者用 `spawn`（可选 `role: scout|worker|reviewer`、`worktree: true`）+ `collect_spawn`。
- **长期会话互通**：让执行者用 `intercom`（`roster` 查在线状态、`ask` 阻塞问答、`send` 支持 `followUp` 异步派发 / `silent` 静默写上下文 / `steer` 运行中纠偏、`cancel` 撤回）。
- **联网与顾问**：执行者默认自带宿主机 `web_search` / `fetch_content` 及 `ask_teacher`（codex/gemini，结果会随 `consultations[]` 返回）。

## 4. 交付与红线
- 完成后若 `artifacts.prUrl` 为空且有 `artifacts.branch`，在宿主机用 `gh pr create` 建 PR，交 Codex 审 diff。
- 只用 `foreman_inspect` / `foreman_read` 看必要片段，**不拉整段会话日志**；`readOnly` 环境不期待写文件；严禁把密钥/token 写进任务、PR 或日志。
