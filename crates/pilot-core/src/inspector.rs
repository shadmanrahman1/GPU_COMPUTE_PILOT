//! Read-only static Python AST inspector built on `rustpython-parser`.
//!
//! Walks Python files in a project directory (skipping `.git`, `.venv`, `__pycache__`,
//! `node_modules`, `target`), parses each module into a Python AST, and detects execution
//! bottlenecks, GPU synchronization traps, missing mixed-precision/compiler opportunities,
//! medical imaging I/O bottlenecks, and frozen protocol markers.

use crate::types::{InspectionReport, OptimizationFinding, OptimizationTier, RiskLevel};
use rustpython_parser::ast::{self, Constant, ExceptHandler, Expr, Mod, Ranged, Stmt};
use rustpython_parser::source_code::{LineIndex, SourceCode};
use rustpython_parser::{Mode, parse};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "target",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
];

/// Performs a read-only AST inspection of all `.py` files under `root`.
///
/// Gracefully skips non-UTF8 or unparseable files with warning notes instead of failing.
pub fn inspect_project(root: &Path) -> InspectionReport {
    let mut report = InspectionReport {
        root_path: root.display().to_string(),
        ..Default::default()
    };

    if !root.exists() {
        report.warnings.push(format!(
            "Inspection root '{}' does not exist",
            root.display()
        ));
        return report;
    }

    let mut ctx = ProjectContext::default();
    let mut py_files = Vec::new();
    collect_files(root, root, &mut py_files, &mut ctx, &mut report);
    py_files.sort();

    for file_path in py_files {
        report.files_scanned += 1;
        let rel = file_path
            .strip_prefix(root)
            .unwrap_or(&file_path)
            .to_string_lossy()
            .replace('\\', "/");

        let bytes = match fs::read(&file_path) {
            Ok(b) => b,
            Err(err) => {
                report.files_skipped += 1;
                report
                    .warnings
                    .push(format!("Skipped '{rel}': I/O error ({err})"));
                continue;
            }
        };

        let source = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => {
                report.files_skipped += 1;
                report
                    .warnings
                    .push(format!("Skipped '{rel}': non-UTF8 file"));
                continue;
            }
        };

        inspect_module_source(&source, &rel, &mut ctx, &mut report);
    }

    finalize_project_report(ctx, &mut report);
    report
}

/// Inspects a single in-memory Python source snippet using `rustpython_parser`.
pub fn inspect_python_source(source: &str, virtual_path: &str) -> InspectionReport {
    let mut report = InspectionReport {
        root_path: virtual_path.to_string(),
        files_scanned: 1,
        ..Default::default()
    };
    let mut ctx = ProjectContext::default();
    inspect_module_source(source, virtual_path, &mut ctx, &mut report);
    finalize_project_report(ctx, &mut report);
    report
}

#[derive(Default)]
struct ProjectContext {
    frameworks: BTreeSet<String>,
    workloads: BTreeSet<String>,
    protocol_markers: BTreeSet<String>,
    uses_pytorch: bool,
    has_training_loop: bool,
    has_amp: bool,
    has_tf32_config: bool,
    has_torch_compile: bool,
    has_conv_or_unet: bool,
    has_channels_last: bool,
    has_medical_imaging_io: bool,
    has_monai_cache_dataset: bool,
    first_training_loc: Option<(String, usize)>,
    first_conv_loc: Option<(String, usize)>,
    first_med_io_loc: Option<(String, usize)>,
}

fn collect_files(
    root: &Path,
    dir: &Path,
    py_files: &mut Vec<std::path::PathBuf>,
    ctx: &mut ProjectContext,
    report: &mut InspectionReport,
) {
    if dir.is_file() {
        if dir.extension().and_then(|e| e.to_str()) == Some("py") {
            py_files.push(dir.to_path_buf());
        }
        return;
    }

    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) => {
            report.warnings.push(format!(
                "Could not read directory '{}': {err}",
                dir.display()
            ));
            return;
        }
    };

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();

        if path.is_dir() {
            if IGNORED_DIRS.iter().any(|ignored| *ignored == name) {
                continue;
            }
            if name.eq_ignore_ascii_case("eval") || name.eq_ignore_ascii_case("registration") {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                ctx.protocol_markers.insert(format!("directory:{rel}"));
            }
            collect_files(root, &path, py_files, ctx, report);
        } else if path.is_file() {
            if name == "AGENTS.md" {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                ctx.protocol_markers.insert(format!("file:{rel}"));
                if let Ok(text) = fs::read_to_string(&path) {
                    scan_protocol_markers_in_text(&text, &rel, ctx);
                }
            }
            if path.extension().and_then(|e| e.to_str()) == Some("py") {
                py_files.push(path);
            }
        }
    }
}

fn scan_protocol_markers_in_text(text: &str, file: &str, ctx: &mut ProjectContext) {
    let lower = text.to_ascii_lowercase();
    for marker in ["resect", "frozen", "registration"] {
        if lower.contains(marker) {
            ctx.protocol_markers.insert(format!("{marker}:{file}"));
        }
    }
}

fn inspect_module_source(
    source: &str,
    rel_path: &str,
    ctx: &mut ProjectContext,
    report: &mut InspectionReport,
) {
    // Check comment/text protocol markers in the source too.
    scan_protocol_markers_in_text(source, rel_path, ctx);

    let parsed = match parse(source, Mode::Module, rel_path) {
        Ok(ast_mod) => ast_mod,
        Err(err) => {
            report.files_skipped += 1;
            report
                .warnings
                .push(format!("Skipped '{rel_path}': Python parse error ({err})"));
            return;
        }
    };

    report.files_parsed += 1;
    let line_index = LineIndex::from_source_text(source);
    let source_code = SourceCode::new(source, &line_index);

    let mut file_ctx = FileVisitor {
        rel_path,
        source_code: &source_code,
        project: ctx,
        findings: &mut report.findings,
        loop_depth: 0,
    };

    if let Mod::Module(module) = parsed {
        file_ctx.visit_stmts(&module.body);
    }
}

struct FileVisitor<'a> {
    rel_path: &'a str,
    source_code: &'a SourceCode<'a, 'a>,
    project: &'a mut ProjectContext,
    findings: &'a mut Vec<OptimizationFinding>,
    loop_depth: usize,
}

impl<'a> FileVisitor<'a> {
    fn line_of<T: Ranged>(&self, node: &T) -> usize {
        self.source_code
            .source_location(node.start())
            .row
            .to_usize()
    }

    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.visit_stmt(stmt);
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDef(node) => {
                for dec in &node.decorator_list {
                    self.visit_expr(dec);
                }
                self.visit_stmts(&node.body);
            }
            Stmt::AsyncFunctionDef(node) => {
                for dec in &node.decorator_list {
                    self.visit_expr(dec);
                }
                self.visit_stmts(&node.body);
            }
            Stmt::ClassDef(node) => {
                for dec in &node.decorator_list {
                    self.visit_expr(dec);
                }
                for base in &node.bases {
                    self.visit_expr(base);
                }
                self.visit_stmts(&node.body);
            }
            Stmt::Return(node) => {
                if let Some(val) = &node.value {
                    self.visit_expr(val);
                }
            }
            Stmt::Delete(node) => {
                for target in &node.targets {
                    self.visit_expr(target);
                }
            }
            Stmt::Assign(node) => {
                for target in &node.targets {
                    self.visit_expr(target);
                }
                self.visit_expr(&node.value);
            }
            Stmt::AugAssign(node) => {
                self.visit_expr(&node.target);
                self.visit_expr(&node.value);
            }
            Stmt::AnnAssign(node) => {
                self.visit_expr(&node.target);
                if let Some(val) = &node.value {
                    self.visit_expr(val);
                }
            }
            Stmt::For(node) => {
                self.visit_expr(&node.iter);
                self.loop_depth += 1;
                self.visit_stmts(&node.body);
                self.loop_depth -= 1;
                self.visit_stmts(&node.orelse);
            }
            Stmt::AsyncFor(node) => {
                self.visit_expr(&node.iter);
                self.loop_depth += 1;
                self.visit_stmts(&node.body);
                self.loop_depth -= 1;
                self.visit_stmts(&node.orelse);
            }
            Stmt::While(node) => {
                self.visit_expr(&node.test);
                self.loop_depth += 1;
                self.visit_stmts(&node.body);
                self.loop_depth -= 1;
                self.visit_stmts(&node.orelse);
            }
            Stmt::If(node) => {
                self.visit_expr(&node.test);
                self.visit_stmts(&node.body);
                self.visit_stmts(&node.orelse);
            }
            Stmt::With(node) => {
                for item in &node.items {
                    self.visit_expr(&item.context_expr);
                }
                self.visit_stmts(&node.body);
            }
            Stmt::AsyncWith(node) => {
                for item in &node.items {
                    self.visit_expr(&item.context_expr);
                }
                self.visit_stmts(&node.body);
            }
            Stmt::Match(node) => {
                self.visit_expr(&node.subject);
                for case in &node.cases {
                    if let Some(guard) = &case.guard {
                        self.visit_expr(guard);
                    }
                    self.visit_stmts(&case.body);
                }
            }
            Stmt::Raise(node) => {
                if let Some(exc) = &node.exc {
                    self.visit_expr(exc);
                }
                if let Some(cause) = &node.cause {
                    self.visit_expr(cause);
                }
            }
            Stmt::Try(node) => {
                self.visit_stmts(&node.body);
                for handler in &node.handlers {
                    let ExceptHandler::ExceptHandler(h) = handler;
                    self.visit_stmts(&h.body);
                }
                self.visit_stmts(&node.orelse);
                self.visit_stmts(&node.finalbody);
            }
            Stmt::TryStar(node) => {
                self.visit_stmts(&node.body);
                for handler in &node.handlers {
                    let ExceptHandler::ExceptHandler(h) = handler;
                    self.visit_stmts(&h.body);
                }
                self.visit_stmts(&node.orelse);
                self.visit_stmts(&node.finalbody);
            }
            Stmt::Assert(node) => {
                self.visit_expr(&node.test);
                if let Some(msg) = &node.msg {
                    self.visit_expr(msg);
                }
            }
            Stmt::Import(node) => {
                for alias in &node.names {
                    self.record_import_name(alias.name.as_str());
                }
            }
            Stmt::ImportFrom(node) => {
                if let Some(module) = &node.module {
                    self.record_import_name(module.as_str());
                }
                for alias in &node.names {
                    let name = alias.name.as_str();
                    if name == "UNet" || name == "DynUNet" || name == "SegResNet" {
                        self.project.has_conv_or_unet = true;
                        self.project
                            .workloads
                            .insert("segmentation_unet".to_string());
                    }
                    if matches!(
                        name,
                        "CacheDataset" | "PersistentDataset" | "SmartCacheDataset"
                    ) {
                        self.project.has_monai_cache_dataset = true;
                    }
                }
            }
            Stmt::Expr(node) => {
                self.visit_expr(&node.value);
            }
            Stmt::TypeAlias(_)
            | Stmt::Global(_)
            | Stmt::Nonlocal(_)
            | Stmt::Pass(_)
            | Stmt::Break(_)
            | Stmt::Continue(_) => {}
        }
    }

    fn record_import_name(&mut self, module: &str) {
        let top = module.split('.').next().unwrap_or(module);
        match top {
            "torch" => {
                self.project.uses_pytorch = true;
                self.project.frameworks.insert("pytorch".to_string());
            }
            "monai" => {
                self.project.frameworks.insert("monai".to_string());
                self.project.has_medical_imaging_io = true;
            }
            "nibabel" => {
                self.project.frameworks.insert("nibabel".to_string());
                self.project.has_medical_imaging_io = true;
            }
            "SimpleITK" => {
                self.project.frameworks.insert("simpleitk".to_string());
                self.project.has_medical_imaging_io = true;
            }
            "diffusers" => {
                self.project.frameworks.insert("diffusers".to_string());
                self.project.workloads.insert("diffusion".to_string());
            }
            "lightning" | "pytorch_lightning" => {
                self.project.frameworks.insert("lightning".to_string());
            }
            "accelerate" => {
                self.project.frameworks.insert("accelerate".to_string());
            }
            "numpy" => {
                self.project.frameworks.insert("numpy".to_string());
            }
            _ => {}
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Call(call) => {
                self.inspect_call(call);
                self.visit_expr(&call.func);
                for arg in &call.args {
                    self.visit_expr(arg);
                }
                for kw in &call.keywords {
                    self.visit_expr(&kw.value);
                }
            }
            Expr::Attribute(attr) => {
                let name = attr.attr.as_str();
                if matches!(name, "channels_last" | "channels_last_3d") {
                    self.project.has_channels_last = true;
                }
                if name == "allow_tf32" {
                    self.project.has_tf32_config = true;
                }
                if matches!(name, "Conv2d" | "Conv3d" | "UNet" | "DynUNet" | "SegResNet") {
                    self.project.has_conv_or_unet = true;
                    if self.project.first_conv_loc.is_none() {
                        self.project.first_conv_loc =
                            Some((self.rel_path.to_string(), self.line_of(attr)));
                    }
                    if matches!(name, "UNet" | "DynUNet" | "SegResNet") {
                        self.project
                            .workloads
                            .insert("segmentation_unet".to_string());
                    }
                }
                self.visit_expr(&attr.value);
            }
            Expr::Name(name) => {
                let ident = name.id.as_str();
                if matches!(
                    ident,
                    "Conv2d" | "Conv3d" | "UNet" | "DynUNet" | "SegResNet"
                ) {
                    self.project.has_conv_or_unet = true;
                    if self.project.first_conv_loc.is_none() {
                        self.project.first_conv_loc =
                            Some((self.rel_path.to_string(), self.line_of(name)));
                    }
                    if matches!(ident, "UNet" | "DynUNet" | "SegResNet") {
                        self.project
                            .workloads
                            .insert("segmentation_unet".to_string());
                    }
                }
                if matches!(ident, "DDPM" | "DDPMScheduler" | "GaussianDiffusion") {
                    self.project.workloads.insert("diffusion".to_string());
                }
            }
            Expr::BoolOp(node) => {
                for v in &node.values {
                    self.visit_expr(v);
                }
            }
            Expr::NamedExpr(node) => {
                self.visit_expr(&node.target);
                self.visit_expr(&node.value);
            }
            Expr::BinOp(node) => {
                self.visit_expr(&node.left);
                self.visit_expr(&node.right);
            }
            Expr::UnaryOp(node) => {
                self.visit_expr(&node.operand);
            }
            Expr::Lambda(node) => {
                self.visit_expr(&node.body);
            }
            Expr::IfExp(node) => {
                self.visit_expr(&node.test);
                self.visit_expr(&node.body);
                self.visit_expr(&node.orelse);
            }
            Expr::Dict(node) => {
                for k in node.keys.iter().flatten() {
                    self.visit_expr(k);
                }
                for v in &node.values {
                    self.visit_expr(v);
                }
            }
            Expr::Set(node) => {
                for e in &node.elts {
                    self.visit_expr(e);
                }
            }
            Expr::List(node) => {
                for e in &node.elts {
                    self.visit_expr(e);
                }
            }
            Expr::Tuple(node) => {
                for e in &node.elts {
                    self.visit_expr(e);
                }
            }
            Expr::ListComp(node) => {
                self.visit_expr(&node.elt);
                for comp in &node.generators {
                    self.visit_expr(&comp.iter);
                    for cond in &comp.ifs {
                        self.visit_expr(cond);
                    }
                }
            }
            Expr::SetComp(node) => {
                self.visit_expr(&node.elt);
                for comp in &node.generators {
                    self.visit_expr(&comp.iter);
                    for cond in &comp.ifs {
                        self.visit_expr(cond);
                    }
                }
            }
            Expr::DictComp(node) => {
                self.visit_expr(&node.key);
                self.visit_expr(&node.value);
                for comp in &node.generators {
                    self.visit_expr(&comp.iter);
                    for cond in &comp.ifs {
                        self.visit_expr(cond);
                    }
                }
            }
            Expr::GeneratorExp(node) => {
                self.visit_expr(&node.elt);
                for comp in &node.generators {
                    self.visit_expr(&comp.iter);
                    for cond in &comp.ifs {
                        self.visit_expr(cond);
                    }
                }
            }
            Expr::Await(node) => self.visit_expr(&node.value),
            Expr::Yield(node) => {
                if let Some(v) = &node.value {
                    self.visit_expr(v);
                }
            }
            Expr::YieldFrom(node) => self.visit_expr(&node.value),
            Expr::Compare(node) => {
                self.visit_expr(&node.left);
                for c in &node.comparators {
                    self.visit_expr(c);
                }
            }
            Expr::FormattedValue(node) => {
                self.visit_expr(&node.value);
            }
            Expr::JoinedStr(node) => {
                for v in &node.values {
                    self.visit_expr(v);
                }
            }
            Expr::Subscript(node) => {
                self.visit_expr(&node.value);
                self.visit_expr(&node.slice);
            }
            Expr::Starred(node) => self.visit_expr(&node.value),
            Expr::Slice(node) => {
                if let Some(l) = &node.lower {
                    self.visit_expr(l);
                }
                if let Some(u) = &node.upper {
                    self.visit_expr(u);
                }
                if let Some(s) = &node.step {
                    self.visit_expr(s);
                }
            }
            Expr::Constant(_) => {}
        }
    }

    fn inspect_call(&mut self, call: &ast::ExprCall) {
        let dotted = expr_to_dotted_name(&call.func);
        let method_name = dotted
            .as_deref()
            .and_then(|s| s.rsplit('.').next())
            .unwrap_or("");
        let line = self.line_of(call);

        // 1. DataLoader(...) parameter checks
        if method_name == "DataLoader" {
            self.project.uses_pytorch = true;
            self.project.frameworks.insert("pytorch".to_string());
            self.check_dataloader_call(call, line);
        }

        // 2. .to(...) / .cuda(...) inside loops without non_blocking=True
        if self.loop_depth > 0 && (method_name == "to" || method_name == "cuda") {
            let has_non_blocking = keyword_is_true(call, "non_blocking");
            if !has_non_blocking {
                self.findings.push(OptimizationFinding {
                    id: "blocking_host_to_device_transfer".to_string(),
                    title: format!("Blocking `.{method_name}()` transfer inside loop"),
                    description: format!(
                        "Call `.{method_name}(...)` inside a loop omits `non_blocking=True`, forcing synchronous host-to-device copy."
                    ),
                    file: self.rel_path.to_string(),
                    line,
                    severity: "medium".to_string(),
                    tier: OptimizationTier::Tier1Execution,
                    risk: RiskLevel::Low,
                    recommendation: format!(
                        "Pass `non_blocking=True` to `.{method_name}(...)` alongside `pin_memory=True` on the DataLoader."
                    ),
                    preserves_protocol: true,
                });
            }
        }

        // 3. Synchronous CPU-GPU sync traps inside loops
        if self.loop_depth > 0 {
            let is_sync_call = matches!(method_name, "item" | "cpu" | "numpy")
                || dotted
                    .as_deref()
                    .is_some_and(|d| d.ends_with("cuda.synchronize"));
            if is_sync_call {
                let call_label = dotted
                    .clone()
                    .unwrap_or_else(|| format!(".{method_name}()"));
                self.findings.push(OptimizationFinding {
                    id: "sync_trap_in_loop".to_string(),
                    title: format!("CPU-GPU synchronization trap `{call_label}` in loop"),
                    description: format!(
                        "Calling `{call_label}` inside a training/evaluation loop stalls the CPU-GPU pipeline on every iteration."
                    ),
                    file: self.rel_path.to_string(),
                    line,
                    severity: "high".to_string(),
                    tier: OptimizationTier::Tier1Execution,
                    risk: RiskLevel::Low,
                    recommendation: "Accumulate metrics on-device as tensors and synchronize only at logging intervals.".to_string(),
                    preserves_protocol: true,
                });
            }
        }

        // 4. Training loop detection
        if method_name == "backward"
            || dotted
                .as_deref()
                .is_some_and(|d| d.contains("optimizer.step") || d.contains("opt.step"))
        {
            self.project.has_training_loop = true;
            self.project.uses_pytorch = true;
            self.project.workloads.insert("training_loop".to_string());
            if self.project.first_training_loc.is_none() {
                self.project.first_training_loc = Some((self.rel_path.to_string(), line));
            }
        }

        // 5. AMP detection
        if matches!(method_name, "autocast" | "GradScaler") {
            self.project.has_amp = true;
        }

        // 6. TF32 / matmul precision detection
        if method_name == "set_float32_matmul_precision" {
            self.project.has_tf32_config = true;
        }

        // 7. AdamW without fused=True
        if method_name == "AdamW" {
            self.project.uses_pytorch = true;
            if !keyword_is_true(call, "fused") {
                self.findings.push(OptimizationFinding {
                    id: "adamw_not_fused".to_string(),
                    title: "AdamW optimizer missing `fused=True`".to_string(),
                    description: "`AdamW` launches multiple per-parameter elementwise kernels when `fused=True` is omitted.".to_string(),
                    file: self.rel_path.to_string(),
                    line,
                    severity: "medium".to_string(),
                    tier: OptimizationTier::Tier2GpuCompute,
                    risk: RiskLevel::Numerical,
                    recommendation: "Enable `fused=True` on `torch.optim.AdamW` on CUDA devices and verify numerical parity.".to_string(),
                    preserves_protocol: true,
                });
            }
        }

        // 8. torch.compile detection
        if dotted.as_deref() == Some("torch.compile")
            || method_name == "compile" && dotted.as_deref().is_some_and(|d| d.contains("torch"))
        {
            self.project.has_torch_compile = true;
        }

        // 9. Conv2d / UNet / memory format detection
        if matches!(
            method_name,
            "Conv2d" | "Conv3d" | "UNet" | "DynUNet" | "SegResNet"
        ) {
            self.project.has_conv_or_unet = true;
            if self.project.first_conv_loc.is_none() {
                self.project.first_conv_loc = Some((self.rel_path.to_string(), line));
            }
            if matches!(method_name, "UNet" | "DynUNet" | "SegResNet") {
                self.project
                    .workloads
                    .insert("segmentation_unet".to_string());
            }
        }

        // 10. Medical imaging / NIfTI I/O calls
        if matches!(
            method_name,
            "ReadImage" | "LoadImage" | "LoadImaged" | "Nifti1Image"
        ) || dotted.as_deref().is_some_and(|d| {
            d.starts_with("nib.") || d.starts_with("nibabel.") || d.starts_with("sitk.")
        }) {
            self.project.has_medical_imaging_io = true;
            if self.project.first_med_io_loc.is_none() {
                self.project.first_med_io_loc = Some((self.rel_path.to_string(), line));
            }
        }

        if matches!(
            method_name,
            "CacheDataset" | "PersistentDataset" | "SmartCacheDataset"
        ) {
            self.project.has_monai_cache_dataset = true;
        }
    }

    fn check_dataloader_call(&mut self, call: &ast::ExprCall, line: usize) {
        let num_workers_val = keyword_int_value(call, "num_workers");
        let missing_or_zero_workers = match num_workers_val {
            Some(n) => n <= 0,
            None => true,
        };
        if missing_or_zero_workers {
            self.findings.push(OptimizationFinding {
                id: "dataloader_num_workers".to_string(),
                title: "DataLoader missing `num_workers > 0`".to_string(),
                description: "Single-process data loading (`num_workers=0` or unset) blocks GPU execution during batch preparation.".to_string(),
                file: self.rel_path.to_string(),
                line,
                severity: "high".to_string(),
                tier: OptimizationTier::Tier1Execution,
                risk: RiskLevel::Low,
                recommendation: "Set `num_workers > 0` (tuned to available CPU cores) on `DataLoader`.".to_string(),
                preserves_protocol: true,
            });
        }

        if !keyword_is_true(call, "pin_memory") {
            self.findings.push(OptimizationFinding {
                id: "dataloader_pin_memory".to_string(),
                title: "DataLoader missing `pin_memory=True`".to_string(),
                description:
                    "Unpinned host memory prevents asynchronous DMA transfers to CUDA devices."
                        .to_string(),
                file: self.rel_path.to_string(),
                line,
                severity: "medium".to_string(),
                tier: OptimizationTier::Tier1Execution,
                risk: RiskLevel::Low,
                recommendation: "Set `pin_memory=True` on `DataLoader` when targeting CUDA GPUs."
                    .to_string(),
                preserves_protocol: true,
            });
        }

        if !keyword_is_true(call, "persistent_workers") {
            self.findings.push(OptimizationFinding {
                id: "dataloader_persistent_workers".to_string(),
                title: "DataLoader missing `persistent_workers=True`".to_string(),
                description: "Without `persistent_workers=True`, worker processes are torn down and respawned on every epoch.".to_string(),
                file: self.rel_path.to_string(),
                line,
                severity: "low".to_string(),
                tier: OptimizationTier::Tier1Execution,
                risk: RiskLevel::Low,
                recommendation: "Set `persistent_workers=True` (when `num_workers > 0`) to avoid per-epoch worker respawn overhead.".to_string(),
                preserves_protocol: true,
            });
        }
    }
}

fn finalize_project_report(ctx: ProjectContext, report: &mut InspectionReport) {
    if ctx.has_training_loop && !ctx.has_amp {
        let (file, line) = ctx
            .first_training_loc
            .clone()
            .unwrap_or_else(|| (report.root_path.clone(), 1));
        report.findings.push(OptimizationFinding {
            id: "missing_amp".to_string(),
            title: "Training loop missing Automatic Mixed Precision (AMP)".to_string(),
            description: "Detected `backward()`/`optimizer.step()` without `autocast` or `GradScaler`.".to_string(),
            file,
            line,
            severity: "high".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            recommendation: "Add `torch.amp.autocast` (FP16 + GradScaler on Turing, BF16 on Ampere+) and validate against G0..G4 gates.".to_string(),
            preserves_protocol: true,
        });
    }

    if ctx.uses_pytorch && ctx.has_training_loop && !ctx.has_tf32_config {
        let (file, line) = ctx
            .first_training_loc
            .clone()
            .unwrap_or_else(|| (report.root_path.clone(), 1));
        report.findings.push(OptimizationFinding {
            id: "missing_tf32".to_string(),
            title: "Missing TF32 matmul precision configuration".to_string(),
            description: "PyTorch training loop does not configure `torch.set_float32_matmul_precision('high')` or `allow_tf32`.".to_string(),
            file,
            line,
            severity: "medium".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            recommendation: "Enable TF32 matmul precision on Ampere/Ada/Hopper GPUs and validate loss/metric parity.".to_string(),
            preserves_protocol: true,
        });
    }

    if ctx.uses_pytorch && ctx.has_training_loop && !ctx.has_torch_compile {
        let (file, line) = ctx
            .first_training_loc
            .clone()
            .unwrap_or_else(|| (report.root_path.clone(), 1));
        report.findings.push(OptimizationFinding {
            id: "missing_torch_compile".to_string(),
            title: "Missing `torch.compile` graph optimization".to_string(),
            description: "Model execution uses eager mode without `torch.compile` kernel fusion.".to_string(),
            file,
            line,
            severity: "medium".to_string(),
            tier: OptimizationTier::Tier2GpuCompute,
            risk: RiskLevel::Numerical,
            recommendation: "Benchmark `torch.compile(model)` after resolving CPU/DataLoader bottlenecks and verify compile overhead amortization.".to_string(),
            preserves_protocol: true,
        });
    }

    if ctx.has_conv_or_unet && !ctx.has_channels_last {
        let (file, line) = ctx
            .first_conv_loc
            .clone()
            .unwrap_or_else(|| (report.root_path.clone(), 1));
        report.findings.push(OptimizationFinding {
            id: "channels_last_opportunity".to_string(),
            title: "Channels-last memory format opportunity for Conv2d/UNet".to_string(),
            description: "Convolutional/UNet layers detected without `torch.channels_last` (NHWC) memory format.".to_string(),
            file,
            line,
            severity: "medium".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            recommendation: "Convert model and 4D inputs to `memory_format=torch.channels_last` for Tensor Core NHWC throughput.".to_string(),
            preserves_protocol: true,
        });
    }

    if ctx.has_medical_imaging_io && !ctx.has_monai_cache_dataset {
        let (file, line) = ctx
            .first_med_io_loc
            .clone()
            .unwrap_or_else(|| (report.root_path.clone(), 1));
        report.findings.push(OptimizationFinding {
            id: "medical_imaging_io_bottleneck".to_string(),
            title: "Medical imaging / NIfTI I/O bottleneck".to_string(),
            description: "Detected `nibabel`/`monai`/`SimpleITK` volumetric loading without `CacheDataset` or pre-decoded tensor caching.".to_string(),
            file,
            line,
            severity: "high".to_string(),
            tier: OptimizationTier::Tier1Execution,
            risk: RiskLevel::Low,
            recommendation: "Use MONAI `CacheDataset` / `PersistentDataset` or pre-decoded cached tensors without altering preprocessing math or splits.".to_string(),
            preserves_protocol: true,
        });
    }

    report.detected_frameworks = ctx.frameworks.into_iter().collect();
    report.detected_workloads = ctx.workloads.into_iter().collect();
    report.protected_protocol_markers = ctx.protocol_markers.into_iter().collect();
    report.preserve_protocol_recommended = !report.protected_protocol_markers.is_empty();

    let mut gaps = BTreeSet::new();
    for f in &report.findings {
        gaps.insert(f.id.clone());
    }
    report.optimization_gaps = gaps.into_iter().collect();
}

fn expr_to_dotted_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) => Some(n.id.as_str().to_string()),
        Expr::Attribute(a) => {
            let prefix = expr_to_dotted_name(&a.value)?;
            Some(format!("{prefix}.{}", a.attr.as_str()))
        }
        _ => None,
    }
}

fn keyword_is_true(call: &ast::ExprCall, kw_name: &str) -> bool {
    call.keywords.iter().any(|kw| {
        kw.arg.as_deref() == Some(kw_name)
            && matches!(
                &kw.value,
                Expr::Constant(c) if matches!(c.value, Constant::Bool(true))
            )
    })
}

fn keyword_int_value(call: &ast::ExprCall, kw_name: &str) -> Option<i64> {
    for kw in &call.keywords {
        if kw.arg.as_deref() == Some(kw_name)
            && let Expr::Constant(c) = &kw.value
            && let Constant::Int(val) = &c.value
        {
            return val.to_string().parse::<i64>().ok();
        }
    }
    None
}
