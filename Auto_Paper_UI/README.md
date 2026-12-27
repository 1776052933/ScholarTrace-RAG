# ScholarTrace RAG（当前界面）

Streamlit 界面通过 HTTP 调用 FastAPI。研究任务由 API 执行，任务进度、结果和论文问答记录写入数据库。右侧「历史任务」可分页查看全部保存的搜索结果，点击可恢复当时的配置、结果和关联的入库进度。打开任务后，刷新同一网址可继续查看。

左侧「检索模型」用于理解查询、生成检索式、评估结果和论文精排。「配置检索模型」支持 DeepSeek、OpenAI、Gemini、Grok、Claude、通义千问、Kimi、GLM 和本地 GGUF 模型。填写所选服务商的 API Key，读取该账号的可用模型，再从下拉列表选中并添加。同一个厂商可以用已配置的密钥依次添加多个型号。模型列表缓存 24 小时，API 开着时定期检查更新，页面也可以手动刷新。旁边的「检索来源」显示通用和定向论文来源。问答区域提供独立的回答模型选择。

## 主要功能

- **论文检索** 支持设置起止年份、最大检索数量和检索轮次。可以浏览候选、选文入库并导出 Markdown 或 CSV。首页也可以直接上传论文或继续最近的对话。
- **我的论文库** 支持批量上传 PDF、筛选论文、管理集合和查看入库状态。勾选 1 至 5 篇已就绪的论文即可开始问答。
- **智能阅读** 支持查看论文导读、切换对话和回答模型、流式追问及查看高亮的 PDF 引用页。单篇问答还可以切换回答速度。

`ui_app.py` 是当前 Streamlit 入口。旧论文关系图（二维树形和三维图形）已从界面移除。

## 启动

推荐按[可复现部署说明](../docs/REPRODUCIBLE_DEPLOYMENT.md)用 Docker Compose 启动 MySQL、Milvus、Redis、API、worker 和 UI。无 Docker 时，先启动本地依赖与 API 并执行 Alembic 迁移，再启动 UI：

```powershell
$env:AUTO_PAPER_API_URL='http://127.0.0.1:8000'
python -m streamlit run Auto_Paper_UI/ui_app.py --server.address 127.0.0.1
```

`run_ui.bat` 只启动界面，请先启动 API。检索模型可以在界面配置，填写的模型密钥会提交给后端。搜索来源密钥和数据库连接在服务端配置。

## 数据

MySQL 存储论文元数据、任务和会话；PDF 保存在配置的数据目录中。Compose 主运行使用 Milvus 存储论文片段并默认执行混合检索加 BGE 重排，具体配置见 [RAG Reader 当前说明](../rag_reader/README.md)。离线测试使用独立的临时数据库与可替换的向量库，不依赖真实模型密钥。
