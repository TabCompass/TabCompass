# 从内部试用到公开发布

当前版本为 1.0.0，限获准人员内部使用。以下步骤是团队建议的发布顺序，各平台可以独立使用。

## GitHub 本地预演

目前只准备 GitHub 源码和 Release 附件。网站负责教程和案例，正式下载入口统一指向 GitHub Releases。暂不向 PyPI、TestPyPI 或 CRAN 提交材料。

从本仓库根目录执行以下命令。使用 Python 3.12、setuptools 77.0.3 或更高版本、wheel 和 R，测试环境按 [贡献指南](../CONTRIBUTING.md) 准备。配置指向组织的私有仓库 [TabCompass/TabCompass](https://github.com/TabCompass/TabCompass)。每次预演都使用新的输出目录。

```sh
python -m unittest discover -s tools -p test_prepare_github.py -v
python tools/prepare_github.py --out dist/github-preview
python tools/check_starter.py dist/github-preview/assets
python dist/github-preview/checkout/TabBench-demo/lightweight/check_release.py --public
```

当前配置为 `approved: false`，最后一条命令应提示尚未批准并退出。预演不修改内部版、不登记版本、不创建仓库、标签或 Release。预演包使用计划中的正式版元数据，留在本机，不能作为内测包分发。

| 本地文件 | 用途 |
| --- | --- |
| [配置](../tools/release/github.json) | 固定本次版本和组织仓库，公开批准状态保持关闭。 |
| [MIT 许可模板](../tools/release/MIT.txt) | 在独立目录生成根目录、Python 和 R 的许可文件。第三方条款另行保留。 |
| [中英文发布说明](../tools/release/RELEASE.md) | 在生成时填入版本号和仓库地址。 |
| `checkout/` | 仅含经过筛选的源码、引用信息、示例、测试、工作流及文档。禁止直接公开整个内部工作区。 |
| `assets/` | 启动 ZIP、Python wheel 和源码包、R 源码包、源码 ZIP、SHA256.txt。 |

核对组织仓库的访问权限和网站下载入口。正式批准针对具体版本和目标仓库单独记录。只有收到批准后才可将配置设为 `true`，在新目录重新生成，并在生成的源码目录执行公开检查。

正式交付时使用已批准的源码，在新目录运行 `python TabBench-demo/lightweight/build_release.py --record-release --out dist/final`，一次生成全部附件并登记同一次构建的启动包校验值。核验该目录内的文件和版本记录，发布说明使用 `RELEASE.md`，标签采用 `v1.0.0`。后续版本需重置批准状态。上述工具均无对外发布能力。

## 版本管理

首个正式版本计划为 `1.0.0`，产品名称显示为 TabCompass 1.0。兼容性修复使用 `1.0.1`，新增兼容功能使用 `1.1.0`。Python、R 和引用信息使用相同的三段版本号。

- [x] 保留旧 TabBench 的[原始记录](../TabBench-demo/lightweight/published.json)，为 TabCompass 建立[独立的发布记录](../TabBench-demo/lightweight/tabcompass-releases.json)。
- [ ] 首次正式发布前保持新记录为空。内部验证使用 `--draft`。确认正式交付后按[构建说明](../tabbench-python/docs/release.md)使用 `--record-release` 登记版本及校验值，核对并提交记录。此命令不会上传文件或改变仓库可见性。

## 1. 私有 GitHub 仓库

- [x] 原仓库已迁移到 TabCompass 组织并更名为 TabCompass。仓库 ID、主分支提交和原三名协作者账号一致。仓库保持 Private。
- [x] 已核对两名组织所有者和四个账号的实际仓库权限。
- [ ] 由组织所有者复核组织默认权限、团队、待处理邀请和应用访问范围。私有仓库中也不放研究原始数据、模型权重、密钥、私人实验记录和本机环境。
- [ ] 按[开发说明](../CONTRIBUTING.md)复建两个包，保存三系统测试结果。验证干净安装、非默认 R 路径、再次启动、在用任务保护及旧模型和历史记录复用。

## 2. 准备公开 GitHub

- [x] TabCompass 计划采用 MIT 许可。当前内部试用版的许可保持不变。
- [x] 已按团队提供的顺序填写 [软件引用信息](../CITATION.cff)、Python 和 R 包的作者与维护者。
- [x] 版权署名采用 `Copyright (c) 2026 TabCompass Contributors`。保留第三方材料的原始声明。
- [ ] 按项目协议核实实际权利人、集体署名与 MIT 公开授权范围，保留书面记录。
- [x] 已确认示例、截图、图表、实验室标识及成员展示范围。案例实验材料由网站维护者负责，软件仓库不收录网站的逐行结果和实验记录。
- [ ] 网站维护者关闭旧版 ZIP 直链，核查站点仓库和历史访问范围，正式发布后再链接 GitHub Releases。
- [ ] 逐项核对[第三方材料](../THIRD_PARTY.md)。分别检查代码、数据、模型权重、依赖、标识与引用。没有再分发授权的材料留在上游，确认下载流程遵守相应条款。
- [x] 使用 [GitHub Issues](https://github.com/TabCompass/TabCompass/issues) 收集普通问题与功能建议。学术合作、敏感问题及无仓库访问权限用户的反馈由 [nofish@zju.edu.cn](mailto:nofish@zju.edu.cn) 接收。
- [x] 已确定最终项目地址，更新使用说明、README、发布清单、Python 和 R 元数据中的 Issues 链接。
- [x] 已准备独立的 MIT 元数据、引用信息、发布说明、双语文档及六个启动入口。内部构建继续使用原有许可。
- [ ] 获得正式发布批准，在独立的发布目录运行 `python TabBench-demo/lightweight/check_release.py --public`，并在三个系统重新验收正式附件。
- [ ] 审核 Git 历史、附件和日志，必要时从审查过的源码另建公开仓库。确认版本号与既有登记不冲突，再制作校验值、标签及 [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。同时提供含 R、Python 及三系统启动器的压缩包。

## 3. Python 安装渠道

当前发行名为 `tabcompass`，导入名和命令均为 `tabcompass`。发布前核查发行名、导入名和命令是否冲突，并在独立环境实测安装、升级和卸载。

- [ ] 获准公开后再使用 [TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)。测试平台也会对外提供文件。
- [ ] 在全新环境验证 wheel、源码包、依赖和启动命令。完成版本及账号审核后再发布至 PyPI。

## 4. R 安装渠道

- [ ] 按 [CRAN 政策](https://cran.r-project.org/web/packages/policies.html)核查维护者信息、许可、包名、外部依赖、大小、联网和文件写入。单独评估 R 包携带 Python wheel、自动安装依赖和缓存的方式。
- [ ] 在干净的 R 环境中执行 `R CMD check --as-cran`，检查没有 Python、网络或可选模型时的行为。补齐手册、示例与提交说明，逐项处理检查结果后提交。
