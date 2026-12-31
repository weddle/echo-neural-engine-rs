//! The ONNX protobuf subset needed by the streaming importers. Tags follow
//! https://github.com/onnx/onnx/blob/main/onnx/onnx.proto. Not a general round-trip editor.
use prost::Message;
use std::collections::HashSet;

#[derive(Clone, PartialEq, Message)]
pub struct ModelProto {
    #[prost(int64, tag = "1")]
    pub ir_version: i64,
    #[prost(string, tag = "2")]
    pub producer_name: String,
    #[prost(message, optional, tag = "7")]
    pub graph: Option<GraphProto>,
    #[prost(message, repeated, tag = "8")]
    pub opset_import: Vec<OperatorSetIdProto>,
    #[prost(message, repeated, tag = "14")]
    pub metadata_props: Vec<StringStringEntryProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct StringStringEntryProto {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(string, tag = "2")]
    pub value: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct OperatorSetIdProto {
    #[prost(string, tag = "1")]
    pub domain: String,
    #[prost(int64, tag = "2")]
    pub version: i64,
}

#[derive(Clone, PartialEq, Message)]
pub struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    pub node: Vec<NodeProto>,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(message, repeated, tag = "5")]
    pub initializer: Vec<TensorProto>,
    #[prost(message, repeated, tag = "11")]
    pub input: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    pub output: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "13")]
    pub value_info: Vec<ValueInfoProto>,
    #[prost(bytes = "vec", repeated, tag = "15")]
    pub sparse_initializer: Vec<Vec<u8>>,
}

#[derive(Clone, PartialEq, Message)]
pub struct NodeProto {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op_type: String,
    #[prost(message, repeated, tag = "5")]
    pub attribute: Vec<AttributeProto>,
    #[prost(string, tag = "7")]
    pub domain: String,
}

#[derive(Clone, PartialEq, Message)]
pub struct AttributeProto {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(float, tag = "2")]
    pub f: f32,
    #[prost(int64, tag = "3")]
    pub i: i64,
    #[prost(bytes = "vec", tag = "4")]
    pub s: Vec<u8>,
    #[prost(float, repeated, tag = "7")]
    pub floats: Vec<f32>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
    #[prost(bytes = "vec", repeated, tag = "9")]
    pub strings: Vec<Vec<u8>>,
    #[prost(int32, tag = "20")]
    pub r#type: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct TensorProto {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub data_type: i32,
    #[prost(float, repeated, tag = "4")]
    pub float_data: Vec<f32>,
    #[prost(int32, repeated, tag = "5")]
    pub int32_data: Vec<i32>,
    #[prost(int64, repeated, tag = "7")]
    pub int64_data: Vec<i64>,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes = "vec", tag = "9")]
    pub raw_data: Vec<u8>,
    #[prost(message, repeated, tag = "13")]
    pub external_data: Vec<StringStringEntryProto>,
    #[prost(int32, tag = "14")]
    pub data_location: i32,
}

#[derive(Clone, PartialEq, Message)]
pub struct ValueInfoProto {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub r#type: Option<TypeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TypeProto {
    #[prost(message, optional, tag = "1")]
    pub tensor_type: Option<TensorTypeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TensorTypeProto {
    #[prost(int32, tag = "1")]
    pub elem_type: i32,
    #[prost(message, optional, tag = "2")]
    pub shape: Option<TensorShapeProto>,
}

#[derive(Clone, PartialEq, Message)]
pub struct TensorShapeProto {
    #[prost(message, repeated, tag = "1")]
    pub dim: Vec<Dimension>,
}

#[derive(Clone, PartialEq, Message)]
pub struct Dimension {
    #[prost(int64, tag = "1")]
    pub dim_value: i64,
    #[prost(string, tag = "2")]
    pub dim_param: String,
}

impl ModelProto {
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > crate::MAX_MODEL_BYTES {
            return Err("ONNX model exceeds size limit".into());
        }
        Self::decode(bytes).map_err(|e| format!("invalid ONNX protobuf: {e}"))
    }
    pub fn encode_bytes(&self) -> Vec<u8> {
        self.encode_to_vec()
    }
}
impl ValueInfoProto {
    pub fn f32(name: &str, shape: &[usize]) -> Self {
        let dim = shape
            .iter()
            .map(|&v| Dimension {
                dim_value: v as i64,
                ..Default::default()
            })
            .collect();
        Self {
            name: name.to_owned(),
            r#type: Some(TypeProto {
                tensor_type: Some(TensorTypeProto {
                    elem_type: 1,
                    shape: Some(TensorShapeProto { dim }),
                }),
            }),
        }
    }
    pub fn shape(&self) -> Result<Vec<usize>, String> {
        let s = self
            .r#type
            .as_ref()
            .and_then(|t| t.tensor_type.as_ref())
            .and_then(|t| t.shape.as_ref())
            .ok_or_else(|| format!("missing shape for {}", self.name))?;
        s.dim
            .iter()
            .map(|d| {
                u16::try_from(d.dim_value)
                    .map(usize::from)
                    .map_err(|_| format!("invalid dimension for {}", self.name))
            })
            .collect()
    }
}
impl NodeProto {
    fn attr(&self, name: &str) -> Option<&AttributeProto> {
        self.attribute.iter().find(|a| a.name == name)
    }
    pub fn int(&self, name: &str, default: i64) -> i64 {
        self.attr(name).map_or(default, |a| a.i)
    }
    pub fn ints(&self, name: &str) -> Option<&[i64]> {
        self.attr(name).map(|a| a.ints.as_slice())
    }
    pub fn float(&self, name: &str, default: f32) -> f32 {
        self.attr(name).map_or(default, |a| a.f)
    }
}
impl TensorProto {
    pub fn shape(&self) -> Result<Vec<usize>, String> {
        self.dims
            .iter()
            .map(|&d| {
                u16::try_from(d)
                    .map(usize::from)
                    .map_err(|_| format!("invalid dimension for {}", self.name))
            })
            .collect()
    }
    pub fn is_empty(&self) -> bool {
        self.raw_data.is_empty()
            && self.float_data.is_empty()
            && self.int32_data.is_empty()
            && self.int64_data.is_empty()
    }
    pub fn f32(&self) -> Result<Vec<f32>, String> {
        if self.data_type != 1 {
            return Err(format!("expected float initializer {}", self.name));
        }
        let data = if self.raw_data.is_empty() {
            self.float_data.clone()
        } else {
            decode(&self.raw_data, f32::from_le_bytes)?
        };
        if data.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite initializer {}", self.name));
        }
        Ok(data)
    }
    pub fn i32(&self) -> Result<Vec<i32>, String> {
        if self.data_type != 6 {
            return Err(format!("expected int32 initializer {}", self.name));
        }
        if self.raw_data.is_empty() {
            Ok(self.int32_data.clone())
        } else {
            decode(&self.raw_data, i32::from_le_bytes)
        }
    }
    pub fn ints(&self) -> Result<Vec<i64>, String> {
        match self.data_type {
            6 => Ok(self.i32()?.into_iter().map(i64::from).collect()),
            7 if self.raw_data.is_empty() => Ok(self.int64_data.clone()),
            7 => decode(&self.raw_data, i64::from_le_bytes),
            _ => Err(format!("expected integer initializer {}", self.name)),
        }
    }
    fn validate(&self) -> Result<(), String> {
        if self.data_location != 0 || !self.external_data.is_empty() {
            return Err("external ONNX tensors are not supported".into());
        }
        let shape = self.shape()?;
        let count = crate::elements(&shape)?;
        let (width, typed) = match self.data_type {
            1 => (4, self.float_data.len()),
            3 => (1, self.int32_data.len()),
            5 => (2, self.int32_data.len()),
            6 => (4, self.int32_data.len()),
            7 => (8, self.int64_data.len()),
            _ => return Err(format!("unsupported initializer type for {}", self.name)),
        };
        // Some exported recurrent graphs omit the contents of zero-initialized history buffers.
        if self.is_empty()
            && self.name.starts_with("streaming_conv_buffer_input_")
            && self.data_type == 1
        {
            return Ok(());
        }
        let sources = [
            self.raw_data.len(),
            self.float_data.len(),
            self.int32_data.len(),
            self.int64_data.len(),
        ];
        if sources.iter().filter(|&&len| len > 0).count() != 1
            || if self.raw_data.is_empty() {
                typed != count
            } else {
                self.raw_data.len() != width * count
            }
        {
            return Err(format!("wrong initializer length for {}", self.name));
        }
        Ok(())
    }
}
fn decode<T, const N: usize>(data: &[u8], f: fn([u8; N]) -> T) -> Result<Vec<T>, String> {
    let (words, tail) = data.as_chunks::<N>();
    if !tail.is_empty() {
        return Err("partial ONNX tensor element".into());
    }
    Ok(words.iter().copied().map(f).collect())
}
impl GraphProto {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.input.is_empty()
            || self.output.is_empty()
            || self.node.is_empty()
            || self.node.len() > 2048
            || self.initializer.len() > 8192
            || !self.sparse_initializer.is_empty()
        {
            return Err("unsupported ONNX graph size or missing inputs/outputs".into());
        }
        let mut names = HashSet::new();
        for t in &self.initializer {
            if t.name.is_empty() || !names.insert(t.name.as_str()) {
                return Err("missing or duplicate initializer name".into());
            }
            t.validate()?;
        }
        for (set, is_input) in [(&self.input, true), (&self.output, false)] {
            let mut unique = std::collections::HashMap::new();
            for v in set {
                if v.name.is_empty() {
                    return Err("missing ONNX binding".into());
                }
                if let Some(previous) = unique.insert(v.name.as_str(), v) {
                    // Some exporters repeat the same input declaration for
                    // initialized convolution history and slice constants.
                    if !is_input || !names.contains(v.name.as_str()) || previous != v {
                        return Err(format!("ambiguous ONNX binding {}", v.name));
                    }
                }
                if let Some(ty) = v.r#type.as_ref().and_then(|t| t.tensor_type.as_ref()) {
                    if ty.shape.is_some() {
                        let s = v.shape()?;
                        crate::elements(&s)?;
                    }
                }
            }
        }
        names.extend(self.input.iter().map(|v| v.name.as_str()));
        for node in &self.node {
            if !matches!(
                node.domain.as_str(),
                "" | "ai.onnx" | "com.amazon" | "com.amazon.nemort" | "com.weddle.ene"
            ) {
                return Err(format!("unsupported ONNX domain {}", node.domain));
            }
            if node
                .input
                .iter()
                .any(|s| !s.is_empty() && !names.contains(s.as_str()))
            {
                return Err(format!("unbound input to {}", node.op_type));
            }
            if node.output.is_empty()
                || node
                    .output
                    .iter()
                    .filter(|s| !s.is_empty())
                    .any(|s| !names.insert(s.as_str()))
            {
                return Err(format!("invalid outputs for {}", node.op_type));
            }
            let mut attrs = HashSet::new();
            for a in &node.attribute {
                if a.name.is_empty()
                    || !attrs.insert(&a.name)
                    || !a.f.is_finite()
                    || a.floats.iter().any(|x| !x.is_finite())
                {
                    return Err(format!("invalid attribute for {}", node.op_type));
                }
            }
        }
        if self.output.iter().any(|s| !names.contains(s.name.as_str())) {
            return Err("unbound ONNX output".into());
        }
        Ok(())
    }
}
