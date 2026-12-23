# 从内部试用到公开发布

当前版本为 1.0.0，限获准人员内部使用。以下步骤是团队建议的发布顺序，各平台可以独立使用。

## 版本管理

首个正式版本计划为 `1.0.0`，产品名称显示为 TabCompass 1.0。兼容性修复使用 `1.0.1`，新增兼容功能使用 `1.1.0`。Python、R 和引用信息使用相同的三段版本号。

- [x] 保留旧 TabBench 的[原始记录](../TabBench-demo/lightweight/published.json)，为 TabCompass 建立[独立的发布记录](../TabBench-demo/lightweight/tabcompass-releases.json)。
- [ ] 首次正式发布前保持新记录为空。内部验证使用 `--draft`。确认正式交付后按[构建说明](../tabbench-python/docs/release.md)使用 `--record-release` 登记版本及校验值，核对并提交记录。此命令不会上传文件或改变仓库可见性。

## 1. 私有 GitHub 仓库

- [ ] 课题组确定组织名、联系邮箱和组织归属。代表学校或机构创建组织前先确认授权。个人账号可先托管私有仓库，待组织建好后再转移。
- [ ] 组织可从 [GitHub Free](https://docs.github.com/en/get-started/learning-about-github/githubs-plans#github-free-for-organizations) 开始。建议两位长期成员分别担任 Owner，其他成员按项目分配权限，每人使用独立账号。参见[创建组织](https://docs.github.com/en/organizations/collaborating-with-groups-in-organizations/creating-a-new-organization-from-scratch)和[组织管理交接](https://docs.github.com/en/organizations/managing-peoples-access-to-your-organization-with-roles/maintaining-ownership-continuity-for-your-organization)。
- [ ] 确认可见性为 Private，检查协作者、组织默认权限及应用访问范围。私有仓库中也不放研究原始数据、模型权重、密钥、私人实验记录和本机环境。
- [ ] 按[开发说明](../CONTRIBUTING.md)复建两个包，保存三系统测试结果。验证干净安装、非默认 R 路径、再次启动、在用任务保护及旧模型和历史记录复用。

## 2. 准备公开 GitHub

- [x] TabCompass 计划采用 MIT 许可。当前内部试用版的许可保持不变。
- [x] 已按团队提供的顺序填写 [软件引用信息](../CITATION.cff)、Python 和 R 包的作者与维护者。
- [x] 版权署名采用 `Copyright (c) 2026 TabCompass Contributors`。保留第三方材料的原始声明。
- [ ] 按项目协议核实实际权利人、集体署名与 MIT 公开授权范围，保留书面记录。
- [ ] 确认示例、截图、评估结果和下载入口的公开范围。
- [ ] 逐项核对[第三方材料](../THIRD_PARTY.md)。分别检查代码、数据、模型权重、依赖、标识与引用。没有再分发授权的材料留在上游，确认下载流程遵守相应条款。
- [x] 使用 [GitHub Issues](https://github.com/N0-F1sh/TabBench/issues) 收集普通问题与功能建议。学术合作、敏感问题及无仓库访问权限用户的反馈由 [nofish@zju.edu.cn](mailto:nofish@zju.edu.cn) 接收。
- [ ] 确定最终项目地址。迁移时同步更新使用说明、README、发布清单、Python 和 R 元数据中的 Issues 链接，并核对中英文教程及下载入口。
- [ ] 获授权后更新三个 LICENSE、R 和 Python 的许可字段及内部版本标记。不要提前移除发布保护。
- [ ] 运行 `python TabBench-demo/lightweight/check_release.py --public` 查看待办。通过此检查仍需权利人批准。当前构建器仅接受内部标记，获批后再增加正式构建流程。
- [ ] 审核 Git 历史、附件和日志，必要时从审查过的源码另建公开仓库。确认版本号与既有登记不冲突，再制作校验值、标签及 [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。同时提供含 R、Python 及三系统启动器的压缩包。

## 3. Python 安装渠道

当前发行名为 `tabcompass`，导入名和命令均为 `tabcompass`。发布前核查发行名、导入名和命令是否冲突，并在独立环境实测安装、升级和卸载。

- [ ] 获准公开后再使用 [TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)。测试平台也会对外提供文件。
- [ ] 在全新环境验证 wheel、源码包、依赖和启动命令。完成版本及账号审核后再发布至 PyPI。

## 4. R 安装渠道

- [ ] 按 [CRAN 政策](https://cran.r-project.org/web/packages/policies.html)核查维护者信息、许可、包名、外部依赖、大小、联网和文件写入。单独评估 R 包携带 Python wheel、自动安装依赖和缓存的方式。
- [ ] 在干净的 R 环境中执行 `R CMD check --as-cran`，检查没有 Python、网络或可选模型时的行为。补齐手册、示例与提交说明，逐项处理检查结果后提交。
