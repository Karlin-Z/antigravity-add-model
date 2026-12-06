源码分享说明

本压缩包包含当前工作区的源码、文档、资源、依赖清单和锁文件，保留打包时尚未提交的源码修改。
不包含 Git 历史、远程仓库配置、node_modules、dist、日志、缓存、运行数据或未跟踪的本地文件。
此包为源码包，不是可直接运行的安装包；模型配置、账号和密钥需自行设置。

准备：安装官方 Antigravity 独立桌面端和 Node.js 22.13 或更高版本。
在解压后的项目目录执行：

npm ci --ignore-scripts
npm run build

关闭 Antigravity 后检查并部署：

node scripts/deploy.mjs --check
node scripts/deploy.mjs

详细安装与可选网关说明参见 README_zh.md。
