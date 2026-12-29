//! Numbers in the parity JSON: JSON has no NaN or infinity, so those are the
//! strings "NaN", "inf" and "-inf", as `parity/snapshot.py` writes them.

use serde::{de, Deserialize, Deserializer, Serializer};

#[derive(Deserialize)]
#[serde(untagged)]
enum Raw {
    Num(f64),
    Str(String),
}

fn from_raw<E: de::Error>(raw: Raw) -> Result<f64, E> {
    match raw {
        Raw::Num(x) => Ok(x),
        Raw::Str(s) => match s.as_str() {
            "NaN" => Ok(f64::NAN),
            "inf" => Ok(f64::INFINITY),
            "-inf" => Ok(f64::NEG_INFINITY),
            _ => Err(E::custom(format!("not a number: {s:?}"))),
        },
    }
}

pub fn de_f64<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    from_raw(Raw::deserialize(d)?)
}

pub fn de_f64x4<'de, D: Deserializer<'de>>(d: D) -> Result<[f64; 4], D::Error> {
    let raw = <[Raw; 4]>::deserialize(d)?;
    let mut out = [0.0; 4];
    for (slot, r) in out.iter_mut().zip(raw) {
        *slot = from_raw(r)?;
    }
    Ok(out)
}

pub fn de_opt_f64x4<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[f64; 4]>, D::Error> {
    let raw = Option::<[Raw; 4]>::deserialize(d)?;
    raw.map(|raw| {
        let mut out = [0.0; 4];
        for (slot, r) in out.iter_mut().zip(raw) {
            *slot = from_raw(r)?;
        }
        Ok(out)
    })
    .transpose()
}

/// A float as the snapshots write it.
pub fn ser_f64<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
    if x.is_nan() {
        s.serialize_str("NaN")
    } else if x.is_infinite() {
        s.serialize_str(if *x > 0.0 { "inf" } else { "-inf" })
    } else {
        s.serialize_f64(*x)
    }
}
