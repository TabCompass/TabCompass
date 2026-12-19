# 从内部试用到公开发布

当前版本为 1.0.0，限获准人员内部使用。以下步骤是团队建议的发布顺序，各平台可以独立使用。

## 1. 私有 GitHub 仓库

- [ ] 课题组确定组织名、联系邮箱和组织归属。代表学校或机构创建组织前先确认授权。个人账号可先托管私有仓库，待组织建好后再转移。
- [ ] 组织可从 [GitHub Free](https://docs.github.com/en/get-started/learning-about-github/githubs-plans#github-free-for-organizations) 开始。建议两位长期成员分别担任 Owner，其他成员按项目分配权限，每人使用独立账号。参见[创建组织](https://docs.github.com/en/organizations/collaborating-with-groups-in-organizations/creating-a-new-organization-from-scratch)和[组织管理交接](https://docs.github.com/en/organizations/managing-peoples-access-to-your-organization-with-roles/maintaining-ownership-continuity-for-your-organization)。
- [ ] 确认可见性为 Private，检查协作者、组织默认权限及应用访问范围。私有仓库中也不放研究原始数据、模型权重、密钥、私人实验记录和本机环境。
- [ ] 按[开发说明](../CONTRIBUTING.md)复建两个包，保存三系统测试结果。验证干净安装、非默认 R 路径、再次启动、在用任务保护及旧模型和历史记录复用。

## 2. 准备公开 GitHub

- [ ] 和导师、学校或单位、代码贡献者及其他权利人逐一确认源码和材料的归属、公开范围、署名与许可选择。确认能否公开示例、截图、评估结果和下载入口。保留书面记录。MIT 仍是备选。
- [ ] 逐项核对[第三方材料](../THIRD_PARTY.md)。分别检查代码、数据、模型权重、依赖、标识与引用。没有再分发授权的材料留在上游，确认下载流程遵守相应条款。
- [ ] 确定公开维护者姓名、邮箱、项目地址、反馈渠道和引用作者次序。更新 CITATION.cff、R DESCRIPTION、Python 元数据、三个 LICENSE 及内部版本标记。不要提前移除发布保护。
- [ ] 运行 `python TabBench-demo/lightweight/check_release.py --public` 查看待办。通过此检查仍需权利人批准。当前构建器仅接受内部标记，获批后再增加正式构建流程。
- [ ] 审核 Git 历史、附件和日志，必要时从审查过的源码另建公开仓库。确认版本号与既有登记不冲突，再制作校验值、标签及 [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。同时提供含 R、Python 及三系统启动器的压缩包。

## 3. Python 安装渠道

[PyPI 上已有其他团队的 tabbench](https://pypi.org/project/tabbench/)。当前发行名为 `tabbench-local`，导入名和命令均为 `tabbench`。发布前核查发行名、导入名和命令是否冲突，并在独立环境实测安装、升级和卸载。

- [ ] 获准公开后再使用 [TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)。测试平台也会对外提供文件。
- [ ] 在全新环境验证 wheel、源码包、依赖和启动命令。完成版本及账号审核后再发布至 PyPI。

## 4. R 安装渠道

- [ ] 按 [CRAN 政策](https://cran.r-project.org/web/packages/policies.html)核查维护者信息、许可、包名、外部依赖、大小、联网和文件写入。单独评估 R 包携带 Python wheel、自动安装依赖和缓存的方式。
- [ ] 在干净的 R 环境中执行 `R CMD check --as-cran`，检查没有 Python、网络或可选模型时的行为。补齐手册、示例与提交说明，逐项处理检查结果后提交。
