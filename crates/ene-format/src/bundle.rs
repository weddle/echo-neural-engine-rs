//! Read original model directories, attaching their Pryon profile to the ONNX in memory.

use crate::onnx::{StringStringEntryProto, ValueInfoProto};
use prost::Message;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

const MAX_MODEL: u64 = 16 << 20;
const MAX_CONFIG: u64 = 1 << 20;
const MAX_BUNDLE: u64 = 64 << 20;
const MANIFEST: &str = "pryon.manifest";
const ENCODER: &str = "encoder/primed_encoder.int8-streaming.onnx";
const HEAD: &str = "multi-wakeword-wakeworddecoder/odyssey_msww.streaming.fixed.int8.onnx";
const SINGLE: &str = "int16_streaming.onnx";

fn file_size(path: &Path, limit: u64) -> io::Result<u64> {
    let meta = path.metadata()?;
    if !meta.is_file() || meta.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected a regular file of at most {limit} bytes"),
        ));
    }
    Ok(meta.len())
}

fn read_limited(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let size = file_size(path, limit)?;
    let mut data = Vec::with_capacity(size as usize);
    File::open(path)?.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file grew beyond limit",
        ));
    }
    Ok(data)
}

/// Read bounded, unmodified model bytes for callers verifying the original file's digest.
pub fn read_model_bytes(path: &Path) -> io::Result<Vec<u8>> {
    read_limited(path, MAX_MODEL)
}

fn inside(root: &Path, path: &Path) -> Result<PathBuf, String> {
    let resolved = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !resolved.starts_with(root) {
        return Err(format!(
            "reference outside model bundle: {}",
            path.display()
        ));
    }
    Ok(resolved)
}

/// Locate the optional encoder and keyword graph in an original listener directory.
pub fn model_paths(root: &Path, odyssey: bool) -> Result<(Option<PathBuf>, PathBuf), String> {
    let base = root
        .canonicalize()
        .map_err(|e| format!("{}: {e}", root.display()))?;
    let model = |name| -> Result<PathBuf, String> {
        let path = root.join(name);
        file_size(&inside(&base, &path)?, MAX_MODEL)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path)
    };
    if odyssey {
        Ok((Some(model(ENCODER)?), model(HEAD)?))
    } else {
        Ok((None, model(SINGLE)?))
    }
}

/// Load a model with its adjacent configuration, if present.
pub fn read_model(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = read_model_bytes(path).map_err(|e| format!("{}: {e}", path.display()))?;
    prepare_model(path, bytes)
}

// Decode just the graph interface, not a second copy of all weights. Appending the
// repeated field also preserves ONNX fields not understood by the lowering subset.
#[derive(Message)]
struct Interface {
    #[prost(message, optional, tag = "7")]
    graph: Option<Outputs>,
    #[prost(message, repeated, tag = "14")]
    properties: Vec<StringStringEntryProto>,
}

#[derive(Message)]
struct Outputs {
    #[prost(message, repeated, tag = "12")]
    outputs: Vec<ValueInfoProto>,
}

fn has_manifest(dir: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(dir.join(MANIFEST)) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

/// Attach a profile to caller-read bytes. Unbundled graphs (including existing
/// metadata), the encoder, and native MLPs pass through unchanged.
pub fn prepare_model(path: &Path, mut bytes: Vec<u8>) -> Result<Vec<u8>, String> {
    if bytes.len() as u64 > MAX_MODEL {
        return Err("model exceeds size limit".into());
    }
    if path.extension().is_some_and(|ext| ext == "mlp") || path.ends_with(ENCODER) {
        return Ok(bytes);
    }
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let dir = path.parent().ok_or("missing model directory")?;
    let playback = dir.ends_with("playback");
    let outer = dir.parent().unwrap_or(dir);
    // Nested playback manifests may describe both roles. The outer manifest
    // binds input and playback to the same directory digest.
    let root = if playback && has_manifest(outer)? {
        outer
    } else if has_manifest(dir)? {
        dir
    } else if !playback && has_manifest(outer)? {
        outer
    } else {
        return Ok(bytes);
    };
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let graph = inside(&root, &path)?;
    let interface =
        Interface::decode(bytes.as_slice()).map_err(|e| format!("invalid ONNX: {e}"))?;
    if interface
        .properties
        .iter()
        .any(|p| p.key == "spotter_bundle")
    {
        return Err("conflicting embedded and adjacent spotter bundles".into());
    }
    let outputs = interface.graph.ok_or("missing ONNX graph")?.outputs;
    // A multi-scorer bundle also holds speaker-ID and voice-activity heads.
    // They consume the same embedding, not the keyword detector's profile.
    if outputs
        .iter()
        .any(|o| matches!(o.name.as_str(), "sid/embeddings" | "dvad/posteriors"))
    {
        return Ok(bytes);
    }
    let role = if playback { "playback" } else { "pryon" };
    let profile = profile(&root, role, &graph, &bytes, &outputs)?;
    Interface {
        graph: None,
        properties: vec![StringStringEntryProto {
            key: "spotter_bundle".into(),
            value: profile.to_string(),
        }],
    }
    .encode(&mut bytes)
    .map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn config(path: &Path) -> Result<String, String> {
    let bytes = read_limited(path, MAX_CONFIG).map_err(|e| format!("{}: {e}", path.display()))?;
    String::from_utf8(bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_json(mut text: Vec<u8>) -> Result<Value, String> {
    // Factory JSON allows a comma before a closing bracket. Do not rewrite
    // strings or turn malformed empty lists such as `[,]` into valid input.
    let mut quoted = false;
    let mut escaped = false;
    let mut previous = None;
    let mut comma = None;
    for i in 0..text.len() {
        let b = text[i];
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
        } else if !b.is_ascii_whitespace() {
            if let (Some(index), b']' | b'}') = (comma.take(), b) {
                text[index] = b' ';
            }
            if b == b',' && !matches!(previous, None | Some(b'[' | b'{' | b',')) {
                comma = Some(i);
            }
            quoted = b == b'"';
            previous = Some(b);
        }
    }
    serde_json::from_slice(&text).map_err(|e| e.to_string())
}

fn json_file(path: &Path) -> Result<Value, String> {
    let data = read_limited(path, MAX_CONFIG).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_json(data).map_err(|e| format!("{}: {e}", path.display()))
}

fn string<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing or invalid {key}"))
}

fn array<'a>(v: &'a Value, key: &str) -> Result<&'a [Value], String> {
    v[key]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("missing or invalid {key}"))
}

#[derive(Default)]
struct Settings {
    values: HashMap<String, (PathBuf, String)>,
    stack: Vec<PathBuf>,
    included_bytes: usize,
    includes: usize,
}

impl Settings {
    fn read(&mut self, root: &Path, path: &Path) -> Result<(), String> {
        let path = inside(root, path)?;
        if self.stack.contains(&path) {
            return Err(format!("cyclic config include: {}", path.display()));
        }
        self.includes += 1;
        if self.stack.len() >= 32 || self.includes > 256 {
            return Err("too many config includes".into());
        }
        let text = config(&path)?;
        self.included_bytes += text.len();
        if self.included_bytes > 4 << 20 {
            return Err("config includes exceed size limit".into());
        }
        let dir = path.parent().ok_or("invalid config path")?;
        self.stack.push(path.clone());
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            if let Some(rest) = line.strip_prefix("INCLUDE") {
                let name = rest
                    .trim_start()
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .filter(|s| {
                        !s.is_empty() && !s.contains('"') && rest.starts_with(char::is_whitespace)
                    })
                    .ok_or_else(|| format!("invalid include in {}", path.display()))?;
                self.read(root, &dir.join(name))?;
            } else if let Some((key, value)) = line.split_once('=') {
                let key = key.trim();
                if matches!(
                    key,
                    "keyword_spotter.config_filepath"
                        | "keyword_spotter.op_config_filepath"
                        | "scorer.multi.config_filepath"
                        | "scorer.nemort_config_json_filepath"
                        | "fe.audio_analysis.samplerate"
                        | "fe.audio_analysis.frame_shift_milli"
                ) {
                    self.values.insert(
                        key.into(),
                        (dir.into(), value.trim().trim_matches('"').into()),
                    );
                }
            }
        }
        self.stack.pop();
        Ok(())
    }

    fn get(&self, key: &str) -> Result<&(PathBuf, String), String> {
        self.values
            .get(key)
            .ok_or_else(|| format!("missing setting {key}"))
    }

    fn file(&self, root: &Path, key: &str) -> Result<PathBuf, String> {
        let (dir, name) = self.get(key)?;
        inside(root, &dir.join(name))
    }
}

fn relative(root: &Path, source: &Path, value: &Value, key: &str) -> Result<PathBuf, String> {
    inside(
        root,
        &source
            .parent()
            .ok_or("invalid source path")?
            .join(string(value, key)?),
    )
}

fn check_scorers(
    root: &Path,
    settings: &Settings,
    graph: &Path,
    entries: &[Value],
) -> Result<(), String> {
    let mut sources = HashSet::new();
    let multi = "scorer.multi.config_filepath";
    if settings.values.contains_key(multi) {
        let file = settings.file(root, multi)?;
        let config = json_file(&file)?;
        let mut scorers = HashMap::new();
        for scorer in array(&config, "scorers")? {
            let name = string(scorer, "name")?;
            if scorers.insert(name, scorer).is_some() {
                return Err(format!("duplicate scorer {name}"));
            }
        }
        let mut used = HashSet::new();
        for entry in entries {
            let names = array(entry, "scorers")?;
            if names.is_empty() {
                return Err("missing keyword scorer".into());
            }
            for name in names {
                let name = name.as_str().ok_or("invalid scorer name")?;
                if used.insert(name) {
                    let scorer = scorers
                        .get(name)
                        .ok_or_else(|| format!("unknown scorer {name}"))?;
                    sources.insert(relative(root, &file, scorer, "scorer.model_filepath")?);
                }
            }
        }
    } else {
        sources.insert(settings.file(root, "scorer.nemort_config_json_filepath")?);
    }
    for source in sources {
        if relative(root, &source, &json_file(&source)?, "model_filepath")? != graph {
            return Err("graph does not match declared keyword scorer".into());
        }
    }
    Ok(())
}

fn check_thresholds(v: &Value) -> Result<(), String> {
    let fields = v.as_object().ok_or("invalid thresholds")?;
    if !v["accept-threshold"].is_number()
        || fields
            .iter()
            .any(|(k, n)| k != "overrides" && !n.is_number())
    {
        return Err("invalid thresholds".into());
    }
    // Preserve every conditional operating point for runtime context selection.
    if fields.contains_key("overrides") {
        for item in array(v, "overrides")? {
            let predicates = array(item, "clientProperties")?;
            if predicates.is_empty()
                || predicates.iter().any(|p| {
                    !p.as_object().is_some_and(|o| o.len() == 2)
                        || string(p, "name").is_err()
                        || p.get("equals").is_none()
                })
            {
                return Err("unsupported client predicate".into());
            }
            if item
                .as_object()
                .ok_or("invalid override")?
                .iter()
                .any(|(k, n)| k != "clientProperties" && !n.is_number())
            {
                return Err("invalid threshold override".into());
            }
        }
    }
    Ok(())
}

fn check_decay(v: &Value) -> Result<(), String> {
    if !v["decay-rate"]
        .as_f64()
        .is_some_and(|rate| (0.0..=1.0).contains(&rate))
    {
        return Err("invalid exponential decay".into());
    }
    Ok(())
}

fn check_spotter(entry: &Value, widths: &HashMap<&str, usize>) -> Result<(), String> {
    let spec = &entry["spotter"];
    check_thresholds(&spec["classification-thresholds"])?;
    if let Some(hmm) = spec.get("hmm-thresholds") {
        check_thresholds(hmm)?;
    }
    spec["lock-period"].as_u64().ok_or("invalid lock period")?;
    let parts = array(spec, "word-component-array")?;
    if parts.is_empty() {
        return Err("missing score components".into());
    }
    let classifier = &entry["classifier"];
    match string(classifier, "type")? {
        "exponential-decay" if parts.len() == 1 => check_decay(classifier)?,
        "moving-average-max-pool" if parts.len() == 1 => {
            if classifier["window-size"].as_u64().unwrap_or_default() == 0
                || classifier["trim-tail"].as_u64().is_none()
            {
                return Err("invalid moving-average pool".into());
            }
        }
        "weighted-geometric-average-aggregator" => {
            let weights = array(classifier, "weights")?;
            if weights.len() != parts.len()
                || weights
                    .iter()
                    .any(|w| w.as_f64().unwrap_or_default() <= 0.0)
            {
                return Err("invalid component weights".into());
            }
        }
        kind => return Err(format!("unsupported classifier or component count: {kind}")),
    }
    if spec.get("posterior-smoothers").is_some() {
        let smoothers = array(spec, "posterior-smoothers")?;
        if smoothers.len() != parts.len() {
            return Err("incorrect smoother count".into());
        }
        for smoother in smoothers {
            if string(smoother, "type")? != "exponential-decay" {
                return Err("unsupported smoother".into());
            }
            check_decay(smoother)?;
        }
    }
    for part in parts {
        for (component, index) in [
            ("scorer-output-component", "scorer-index"),
            ("keyword-start-end-component", "keyword-start-scorer-index"),
            ("keyword-start-end-component", "keyword-end-scorer-index"),
        ] {
            let name = string(&part[component], "name")?;
            let width = widths.get(name).copied().unwrap_or_default();
            if part[index].as_u64().is_none_or(|i| i >= width as u64) {
                return Err(format!("invalid output {name}: {index}"));
            }
        }
    }
    Ok(())
}

fn check_machine(machine: &Value, spotters: &Map<String, Value>) -> Result<(), String> {
    let states = machine.as_object().ok_or("invalid state machine")?;
    let target = |name: &str| -> Result<(), String> {
        if !machine[name]["rules"].is_array() {
            return Err(format!("unknown state {name}"));
        }
        Ok(())
    };
    target(string(machine, "initial")?)?;
    for state in states.values().filter(|v| v.get("rules").is_some()) {
        for rule in array(state, "rules")? {
            if !spotters.contains_key(string(rule, "name")?) {
                return Err("unknown transition spotter".into());
            }
            target(string(rule, "next")?)?;
        }
        if let Some(timeout) = state.get("timeout").filter(|v| !v.is_null()) {
            target(string(timeout, "next")?)?;
            timeout["duration"]
                .as_u64()
                .ok_or("invalid timeout duration")?;
        }
    }
    Ok(())
}

fn profile(
    root: &Path,
    role: &str,
    graph: &Path,
    bytes: &[u8],
    outputs: &[ValueInfoProto],
) -> Result<Value, String> {
    let manifest = json_file(&inside(root, &root.join(MANIFEST))?)?;
    let source = string(&manifest["models"][role], "config_file_path")?;
    let mut settings = Settings::default();
    settings.read(root, &root.join(source))?;
    if settings
        .get("fe.audio_analysis.samplerate")?
        .1
        .parse::<u32>()
        != Ok(16000)
        || settings
            .get("fe.audio_analysis.frame_shift_milli")?
            .1
            .parse::<u32>()
            != Ok(10)
    {
        return Err("unsupported frontend timebase".into());
    }
    let kw = settings.file(root, "keyword_spotter.config_filepath")?;
    let mut keyword = json_file(&kw)?;
    let entries = keyword
        .get_mut("keyword-orchestra")
        .and_then(|o| o.get_mut("keyword-spotters"))
        .and_then(Value::as_array_mut)
        .filter(|v| !v.is_empty())
        .ok_or("missing keyword spotters")?;
    check_scorers(root, &settings, graph, entries)?;
    let mut widths = HashMap::new();
    for output in outputs {
        if output.name.starts_with("conv_buffer_output/")
            || output.name.starts_with("streaming_conv_buffer_output_")
        {
            continue;
        }
        let width = output.shape()?.last().copied().unwrap_or_default();
        if widths.insert(output.name.as_str(), width).is_some() {
            return Err("duplicate graph output".into());
        }
    }
    let mut spotters = Map::new();
    for entry in entries.drain(..) {
        let name = string(&entry, "name")?;
        check_spotter(&entry, &widths).map_err(|e| format!("{name}: {e}"))?;
        if spotters.insert(name.to_owned(), entry).is_some() {
            return Err("duplicate keyword spotter".into());
        }
    }
    let op = "keyword_spotter.op_config_filepath";
    let machine = if settings.values.contains_key(op) {
        let machine = json_file(&settings.file(root, op)?)?;
        check_machine(&machine, &spotters)?;
        machine
    } else {
        Value::Null
    };
    let mut bundle = json!({
        "schema_version": 1, "role": role, "bundle_sha256": digest(root, graph, bytes)?,
        "keyword_config": kw.strip_prefix(root).map_err(|e| e.to_string())?,
        "sample_rate": 16000, "hop_ms": 10, "blockers": [],
    });
    bundle["spotters"] = Value::Object(spotters);
    bundle["state_machine"] = machine;
    Ok(bundle)
}

fn enumerate(
    root: &Path,
    dir: &Path,
    paths: &mut Vec<PathBuf>,
    count: &mut usize,
) -> Result<(), String> {
    for item in fs::read_dir(dir).map_err(|e| e.to_string())? {
        *count += 1;
        if *count > 4096 {
            return Err("too many bundle entries".into());
        }
        let item = item.map_err(|e| e.to_string())?;
        let path = item.path();
        let kind = item.file_type().map_err(|e| e.to_string())?;
        if kind.is_dir() {
            if path.components().count() > root.components().count() + 32 {
                return Err("bundle nested too deeply".into());
            }
            enumerate(root, &path, paths, count)?;
        } else if path.extension().is_none_or(|ext| ext != "ene") {
            if kind.is_symlink() && inside(root, &path)?.is_dir() {
                continue;
            }
            paths.push(path);
        }
    }
    Ok(())
}

// Hash relative path + NUL + binary content SHA-256, in component-wise order.
// Reuse caller bytes for the selected graph rather than reopening it after validation.
fn digest(root: &Path, graph: &Path, bytes: &[u8]) -> Result<String, String> {
    let mut paths = Vec::new();
    enumerate(root, root, &mut paths, &mut 0)?;
    paths.sort_unstable();
    let mut budget = MAX_BUNDLE;
    let mut hash = Sha256::new();
    for path in paths {
        let name = path
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .to_str()
            .ok_or("non-UTF8 bundle path")?;
        hash.update(name.as_bytes());
        hash.update([0]);
        let file = inside(root, &path)?;
        let mut content = Sha256::new();
        let size = if file == graph {
            content.update(bytes);
            bytes.len() as u64
        } else {
            let limit = budget.min(MAX_MODEL);
            file_size(&file, limit).map_err(|e| format!("{name}: {e}"))?;
            let mut reader = File::open(&file)
                .map_err(|e| e.to_string())?
                .take(limit + 1);
            let size = io::copy(&mut reader, &mut content).map_err(|e| e.to_string())?;
            if size > limit {
                return Err("bundle file exceeds size limit".into());
            }
            size
        };
        budget = budget
            .checked_sub(size)
            .ok_or("bundle exceeds size limit")?;
        hash.update(content.finalize());
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{GraphProto, ModelProto};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "model-profile-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path.canonicalize().unwrap())
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn graph() -> Vec<u8> {
        ModelProto {
            graph: Some(GraphProto {
                output: vec![ValueInfoProto::f32("scores", &[1, 2])],
                ..Default::default()
            }),
            metadata_props: vec![StringStringEntryProto {
                key: "source".into(),
                value: "example".into(),
            }],
            ..Default::default()
        }
        .encode_to_vec()
    }

    fn fixture(root: &Path) {
        fs::create_dir(root.join("playback")).unwrap();
        fs::write(
            root.join(MANIFEST),
            r#"{"models":{
            "pryon":{"config_file_path":"main.cfg"},
            "playback":{"config_file_path":"playback/main.cfg"},
        }}"#,
        )
        .unwrap();
        fs::write(
            root.join("common.cfg"),
            r#"
            fe.audio_analysis.samplerate = 16000
            fe.audio_analysis.frame_shift_milli = 10
            keyword_spotter.config_filepath = "kw.json"
        "#,
        )
        .unwrap();
        fs::write(
            root.join("kw.json"),
            r#"{"keyword-orchestra":{"keyword-spotters":[{
            "name":"EXAMPLE",
            "classifier":{"type":"exponential-decay","decay-rate":0.5},
            "spotter":{
                "classification-thresholds":{"accept-threshold":0.6,"overrides":[{
                    "clientProperties":[{"name":"Alarm","equals":1}],"accept-threshold":0.4
                }]},
                "lock-period":50,
                "word-component-array":[{
                    "scorer-output-component":{"name":"scores"},"scorer-index":1,
                    "keyword-start-end-component":{"name":"scores"},
                    "keyword-start-scorer-index":0,"keyword-end-scorer-index":1
                }]
            }
        }]}}"#,
        )
        .unwrap();
        for (dir, prefix) in [(root.to_path_buf(), ""), (root.join("playback"), "../")] {
            fs::write(dir.join(SINGLE), graph()).unwrap();
            fs::write(dir.join("main.cfg"), format!(
                "INCLUDE \"{prefix}common.cfg\" # relative to this file\nscorer.nemort_config_json_filepath = \"scorer.json\""
            )).unwrap();
            fs::write(
                dir.join("scorer.json"),
                json!({"model_filepath":SINGLE}).to_string(),
            )
            .unwrap();
        }
    }

    fn bundle(path: &Path) -> Value {
        let model = ModelProto::decode(read_model(path).unwrap().as_slice()).unwrap();
        assert_eq!(model.metadata_props[0].key, "source");
        assert_eq!(model.metadata_props[1].key, "spotter_bundle");
        serde_json::from_str(&model.metadata_props[1].value).unwrap()
    }

    #[test]
    fn playback_and_input_share_the_outer_digest_and_keep_conditional_thresholds() {
        let temp = Temp::new();
        let root = &temp.0;
        fixture(root);
        fs::write(root.join("playback").join(MANIFEST), "{}").unwrap();
        let (_, path) = model_paths(root, false).unwrap();
        let input = bundle(&path);
        let playback = bundle(&root.join("playback").join(SINGLE));
        assert_eq!(input["role"], "pryon");
        assert_eq!(playback["role"], "playback");
        assert_eq!(input["bundle_sha256"], playback["bundle_sha256"]);
        let thresholds = &playback["spotters"]["EXAMPLE"]["spotter"]["classification-thresholds"];
        assert_eq!(thresholds["overrides"][0]["accept-threshold"], 0.4);
        assert!(thresholds.get("notify-threshold").is_none());
        fs::write(root.join("labels.txt"), "test").unwrap();
        assert_ne!(bundle(&path)["bundle_sha256"], input["bundle_sha256"]);
    }

    #[test]
    fn multi_scorer_follows_only_named_decoders_and_leaves_encoder_raw() {
        let temp = Temp::new();
        let root = &temp.0;
        fixture(root);
        for name in [ENCODER, HEAD] {
            let path = root.join(name);
            fs::create_dir(path.parent().unwrap()).unwrap();
            fs::write(path, graph()).unwrap();
        }
        fs::write(
            root.join("main.cfg"),
            "INCLUDE \"common.cfg\"\nscorer.multi.config_filepath = \"multi.json\"",
        )
        .unwrap();
        fs::write(
            root.join("multi.json"),
            r#"{"scorers":[
            {"name":"unused","scorer.model_filepath":"unused.json"},
            {"name":"keyword","scorer.model_filepath":"scorer.json"}
        ]}"#,
        )
        .unwrap();
        fs::write(
            root.join("scorer.json"),
            json!({"model_filepath":HEAD}).to_string(),
        )
        .unwrap();
        let kw = root.join("kw.json");
        let mut keyword = json_file(&kw).unwrap();
        keyword["keyword-orchestra"]["keyword-spotters"][0]["scorers"] = json!(["keyword"]);
        fs::write(&kw, keyword.to_string()).unwrap();
        let (encoder, head) = model_paths(root, true).unwrap();
        assert_eq!(read_model(&encoder.unwrap()).unwrap(), graph());
        assert_eq!(bundle(&head)["keyword_config"], "kw.json");
        let aux = root.join("voice-activity.onnx");
        let mut model = crate::onnx::ModelProto::decode_bytes(&graph()).unwrap();
        model.graph.as_mut().unwrap().output[0].name = "dvad/posteriors".into();
        let raw = model.encode_bytes();
        fs::write(&aux, &raw).unwrap();
        assert_eq!(read_model(&aux).unwrap(), raw);
        fs::write(root.join("multi.json"), r#"{"scorers":[]}"#).unwrap();
        assert!(read_model(&head).unwrap_err().contains("unknown scorer"));
    }

    #[test]
    fn retains_metadata_without_sidecars_and_reads_native_mlp_in_a_bundle() {
        let temp = Temp::new();
        let path = temp.0.join(SINGLE);
        let mut model = ModelProto::decode(graph().as_slice()).unwrap();
        model.metadata_props.push(StringStringEntryProto {
            key: "spotter_bundle".into(),
            value: json!({"role":"pryon"}).to_string(),
        });
        let original = model.encode_to_vec();
        fs::write(&path, &original).unwrap();
        assert_eq!(read_model(&path).unwrap(), original);
        fs::write(temp.0.join(MANIFEST), "{}").unwrap();
        let mlp = temp.0.join("example.mlp");
        fs::write(&mlp, b"native network").unwrap();
        assert_eq!(read_model(&mlp).unwrap(), b"native network");
    }

    #[test]
    fn rejects_different_scorer_graph_and_out_of_range_output() {
        let temp = Temp::new();
        let root = &temp.0;
        fixture(root);
        let path = root.join(SINGLE);
        fs::write(
            root.join("scorer.json"),
            json!({"model_filepath":format!("playback/{SINGLE}")}).to_string(),
        )
        .unwrap();
        assert!(read_model(&path)
            .unwrap_err()
            .contains("declared keyword scorer"));
        fs::write(
            root.join("scorer.json"),
            json!({"model_filepath":SINGLE}).to_string(),
        )
        .unwrap();
        let mut model = ModelProto::decode(graph().as_slice()).unwrap();
        model.graph.as_mut().unwrap().output = vec![ValueInfoProto::f32("scores", &[1, 1])];
        assert!(prepare_model(&path, model.encode_to_vec())
            .unwrap_err()
            .contains("invalid output"));
    }

    #[test]
    fn rejects_escaping_and_recursive_includes() {
        let temp = Temp::new();
        let root = temp.0.join("bundle");
        fs::create_dir(&root).unwrap();
        fixture(&root);
        fs::write(temp.0.join("outside"), "").unwrap();
        let path = root.join(SINGLE);
        fs::write(root.join("main.cfg"), "INCLUDE \"../outside\"").unwrap();
        assert!(read_model(&path)
            .unwrap_err()
            .contains("outside model bundle"));
        fs::write(root.join("main.cfg"), "INCLUDE \"main.cfg\"").unwrap();
        assert!(read_model(&path).unwrap_err().contains("cyclic"));
    }

    #[test]
    fn rejects_non_files_and_oversize_models_before_reading() {
        let temp = Temp::new();
        let path = temp.0.join(SINGLE);
        assert_eq!(
            read_model_bytes(&path).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert!(read_model_bytes(&temp.0).is_err());
        File::create(&path).unwrap().set_len(MAX_MODEL + 1).unwrap();
        assert!(read_model_bytes(&path).is_err());
        assert!(model_paths(&temp.0, false).is_err());
    }

    #[test]
    fn factory_commas_leave_escaped_quotes_and_string_contents_intact() {
        let v = parse_json(br#"{"key":["a\",]",],}"#.to_vec()).unwrap();
        assert_eq!(v["key"][0], "a\",]");
        assert!(parse_json(b"[,]".to_vec()).is_err());
    }
}
