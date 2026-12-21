# Changelog

All notable changes to TierMem Core are documented in this file.

## v1.2.0

### 中文

- **v3 Web 控制台正式上线**：内置中英双语 10 个视图（总览、记忆、检索、知识图谱、护栏、候选审核、上下文编译、目录、审计活动、设置），拆分自包含的 `app.js` / `i18n.js` / `styles.css` 静态资源，零外部 CDN 依赖，保持登录鉴权与全部 REST 接口兼容。
- **许可证连续性**：继续采用严格的 **MIT + No-Claude Exception**（`LicenseRef-MIT-No-Claude`），许可证元数据与安装包保持一致。
- **静态路由与打包修复**：为拆分后的静态资源提供公开访问路由；打包数据补充 `web/*.js` 与 `web/*.css`，确保 wheel 安装后 Web UI 资源完整可用。
- **清理预览遗留**：移除 race preview 变体与临时预览路由，更新 Web UI 相关测试。

### English

- **v3 Web Console UI promoted**: built-in bilingual zh/en console with 10 views (overview, memories, recall, graph, guardrails, candidates, context, directory, activity, settings), using self-contained split `app.js` / `i18n.js` / `styles.css` assets with zero external CDN dependencies while keeping login auth and all REST endpoints compatible.
- **License continuity**: continues to ship under the strict **MIT + No-Claude Exception** (`LicenseRef-MIT-No-Claude`), with consistent license metadata in the package.
- **Static routes and packaging fixes**: public static routes now serve the split assets, and package data includes `web/*.js` and `web/*.css` so wheel installs ship complete Web UI assets.
- **Preview cleanup**: removed race preview variants and the temporary preview route, and updated the Web UI tests.

## v1.1.0

- Adopted **MIT + No-Claude Exception** (`LicenseRef-MIT-No-Claude`), added architecture docs, and shipped multi-platform CLI integration guidance.
