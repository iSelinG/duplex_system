import path from "node:path";
import { pathToFileURL } from "node:url";
const skill="/Users/iselin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations";
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const workspaceDir="/Users/iselin/code/FullDuplex/soulx-woasr-swift-main-refactor";
const result=await finalizePresentation({
  explicitTotalSlideCount:1,
  requiredNativeTableOwnerSlides:[],
  requiredNativeChartOwnerSlides:[],
  workspaceDir,
  candidatePath:path.join(workspaceDir,".codex-ppt-build/single-draft.pptx"),
  finalPath:path.join(workspaceDir,"docs/语义VAD策略方案_单页版.pptx"),
  pythonExecutable:"/Users/iselin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3",
  integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","15240000,8572500","--validate-heading-fit"],
  fontPolicy:{basis:"design",families:["Arial"]},
  verifyArtifactToolImport:true,
  receiptPath:path.join(workspaceDir,".codex-ppt-build/single-validation.json"),
});
console.log(JSON.stringify(result));
