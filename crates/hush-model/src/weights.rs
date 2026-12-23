use std::collections::HashMap;
use std::fmt;

const MAGIC: &[u8; 8] = b"HUSHW001";

#[derive(Debug)]
pub enum WeightsError {
    BadMagic,
    Truncated,
    BadName,
    Missing(String),
    Shape {
        name: String,
        want: Vec<usize>,
        got: Vec<usize>,
    },
}

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WeightsError::BadMagic => write!(f, "not a hush weight file (bad magic)"),
            WeightsError::Truncated => write!(f, "weight file is truncated"),
            WeightsError::BadName => write!(f, "weight file has a tensor name that is not UTF-8"),
            WeightsError::Missing(n) => write!(f, "weight file has no tensor named {n}"),
            WeightsError::Shape { name, want, got } => {
                write!(f, "tensor {name} has shape {got:?}, expected {want:?}")
            }
        }
    }
}

impl std::error::Error for WeightsError {}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Named f32 tensors in the layout documented in docs/weights-format.md.
#[derive(Clone, Debug, Default)]
pub struct Weights {
    tensors: HashMap<String, Tensor>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], WeightsError> {
        let end = self.pos.checked_add(n).ok_or(WeightsError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(WeightsError::Truncated)?;
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, WeightsError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

impl Weights {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, WeightsError> {
        let mut r = Reader { buf, pos: 0 };
        if r.take(8)? != MAGIC {
            return Err(WeightsError::BadMagic);
        }
        let n = r.u32()? as usize;
        let mut meta = Vec::new();
        for _ in 0..n {
            let len = u16::from_le_bytes(r.take(2)?.try_into().unwrap()) as usize;
            let name = std::str::from_utf8(r.take(len)?)
                .map_err(|_| WeightsError::BadName)?
                .to_string();
            let ndim = r.take(1)?[0] as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(r.u32()? as usize);
            }
            meta.push((name, shape));
        }
        r.pos += (4 - r.pos % 4) % 4;
        let mut tensors = HashMap::new();
        for (name, shape) in meta {
            let count: usize = shape.iter().product();
            let bytes = r.take(count.checked_mul(4).ok_or(WeightsError::Truncated)?)?;
            let data = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            tensors.insert(name, Tensor { shape, data });
        }
        Ok(Weights { tensors })
    }

    pub fn insert(&mut self, name: &str, shape: &[usize], data: Vec<f32>) {
        self.tensors.insert(
            name.to_string(),
            Tensor {
                shape: shape.to_vec(),
                data,
            },
        );
    }

    pub fn get(&self, name: &str) -> Result<&Tensor, WeightsError> {
        self.tensors
            .get(name)
            .ok_or_else(|| WeightsError::Missing(name.to_string()))
    }

    /// Fetch a tensor and check its shape.
    pub fn expect(&self, name: &str, shape: &[usize]) -> Result<&Tensor, WeightsError> {
        let t = self.get(name)?;
        if t.shape != shape {
            return Err(WeightsError::Shape {
                name: name.to_string(),
                want: shape.to_vec(),
                got: t.shape.clone(),
            });
        }
        Ok(t)
    }

    /// Serialize in the documented layout, tensors sorted by name.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        let mut b = MAGIC.to_vec();
        b.extend((names.len() as u32).to_le_bytes());
        for n in &names {
            let t = &self.tensors[*n];
            b.extend((n.len() as u16).to_le_bytes());
            b.extend(n.as_bytes());
            b.push(t.shape.len() as u8);
            for d in &t.shape {
                b.extend((*d as u32).to_le_bytes());
            }
        }
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
        for n in &names {
            for v in &self.tensors[*n].data {
                b.extend(v.to_le_bytes());
            }
        }
        b
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(items: &[(&str, &[u32], &[f32])]) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend((items.len() as u32).to_le_bytes());
        for (name, shape, _) in items {
            b.extend((name.len() as u16).to_le_bytes());
            b.extend(name.as_bytes());
            b.push(shape.len() as u8);
            for d in *shape {
                b.extend(d.to_le_bytes());
            }
        }
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
        for (_, _, data) in items {
            for v in *data {
                b.extend(v.to_le_bytes());
            }
        }
        b
    }

    #[test]
    fn reads_tensors_with_unaligned_header() {
        let bytes = encode(&[("a", &[3], &[1.0, 2.0, 3.0]), ("bbb", &[2, 2], &[4.0; 4])]);
        let w = Weights::from_bytes(&bytes).unwrap();
        assert_eq!(w.get("a").unwrap().data, vec![1.0, 2.0, 3.0]);
        assert_eq!(w.expect("bbb", &[2, 2]).unwrap().data.len(), 4);
        assert!(matches!(
            w.expect("bbb", &[4]),
            Err(WeightsError::Shape { .. })
        ));
        assert!(matches!(w.get("zz"), Err(WeightsError::Missing(_))));
    }

    #[test]
    fn round_trips_through_bytes() {
        let mut w = Weights::default();
        w.insert("x", &[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        w.insert("long.name", &[1], vec![-7.5]);
        let back = Weights::from_bytes(&w.to_bytes()).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back.get("x").unwrap().data, w.get("x").unwrap().data);
        assert_eq!(back.get("long.name").unwrap().shape, vec![1]);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(matches!(
            Weights::from_bytes(b"NOTHUSH!0000"),
            Err(WeightsError::BadMagic)
        ));
        let mut bytes = encode(&[("a", &[3], &[1.0, 2.0, 3.0])]);
        bytes.truncate(bytes.len() - 2);
        assert!(matches!(
            Weights::from_bytes(&bytes),
            Err(WeightsError::Truncated)
        ));
    }
}
