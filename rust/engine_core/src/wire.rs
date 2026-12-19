//! The worker-to-front-end output message, encoded by the core.
//!
//! The layout is the msgpack array the Python `wire.Output` struct encodes:
//! `[seq_ids, tokens, logprobs, prompt_logprobs, finished, errors,
//! control_ack, error_codes]`. A row of one token is a scalar, a row of
//! several a list. A row's logprobs are nil or `[logprob, [top ids], [top
//! logprobs]]`; `prompt_logprobs` maps a request to one entry per prompt
//! position, nil or `[token, logprob, [top ids], [top logprobs]]`. Floats
//! are doubles, as Python encodes them.

use crate::plan::Output;

fn uint(buf: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        buf.push(v as u8);
    } else if v <= 0xff {
        buf.extend_from_slice(&[0xcc, v as u8]);
    } else if v <= 0xffff {
        buf.push(0xcd);
        buf.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= 0xffff_ffff {
        buf.push(0xce);
        buf.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        buf.push(0xcf);
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

fn int(buf: &mut Vec<u8>, v: i64) {
    if v >= 0 {
        uint(buf, v as u64);
    } else if v >= -32 {
        buf.push(v as i8 as u8);
    } else if v >= i8::MIN as i64 {
        buf.extend_from_slice(&[0xd0, v as i8 as u8]);
    } else if v >= i16::MIN as i64 {
        buf.push(0xd1);
        buf.extend_from_slice(&(v as i16).to_be_bytes());
    } else if v >= i32::MIN as i64 {
        buf.push(0xd2);
        buf.extend_from_slice(&(v as i32).to_be_bytes());
    } else {
        buf.push(0xd3);
        buf.extend_from_slice(&v.to_be_bytes());
    }
}

fn header(buf: &mut Vec<u8>, len: usize, fix: u8, b16: u8, b32: u8) {
    if len < 16 {
        buf.push(fix | len as u8);
    } else if len <= 0xffff {
        buf.push(b16);
        buf.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        buf.push(b32);
        buf.extend_from_slice(&(len as u32).to_be_bytes());
    }
}

fn array(buf: &mut Vec<u8>, len: usize) {
    header(buf, len, 0x90, 0xdc, 0xdd);
}

fn map(buf: &mut Vec<u8>, len: usize) {
    header(buf, len, 0x80, 0xde, 0xdf);
}

fn str(buf: &mut Vec<u8>, s: &str) {
    let len = s.len();
    if len < 32 {
        buf.push(0xa0 | len as u8);
    } else if len <= 0xff {
        buf.extend_from_slice(&[0xd9, len as u8]);
    } else if len <= 0xffff {
        buf.push(0xda);
        buf.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        buf.push(0xdb);
        buf.extend_from_slice(&(len as u32).to_be_bytes());
    }
    buf.extend_from_slice(s.as_bytes());
}

const NIL: u8 = 0xc0;

fn float(buf: &mut Vec<u8>, v: f64) {
    buf.push(0xcb);
    buf.extend_from_slice(&v.to_be_bytes());
}

fn top(buf: &mut Vec<u8>, ids: &[u32], vals: &[f64]) {
    array(buf, ids.len());
    for &id in ids {
        uint(buf, id as u64);
    }
    array(buf, vals.len());
    for &v in vals {
        float(buf, v);
    }
}

/// `out` as the front end reads it.
pub fn encode_output(out: &Output) -> Vec<u8> {
    let mut buf = Vec::with_capacity(16 + 8 * out.seq_ids.len());
    array(&mut buf, 10);
    array(&mut buf, out.seq_ids.len());
    for &id in &out.seq_ids {
        uint(&mut buf, id);
    }
    array(&mut buf, out.tokens.len());
    for row in &out.tokens {
        if let [t] = row[..] {
            int(&mut buf, t as i64);
        } else {
            array(&mut buf, row.len());
            for &t in row {
                int(&mut buf, t as i64);
            }
        }
    }
    array(&mut buf, out.seq_ids.len());
    for row in &out.logprobs {
        match row {
            None => buf.push(NIL),
            Some((v, ids, vals)) => {
                array(&mut buf, 3);
                float(&mut buf, *v);
                top(&mut buf, ids, vals);
            }
        }
    }
    buf.resize(buf.len() + out.seq_ids.len().saturating_sub(out.logprobs.len()), NIL);
    map(&mut buf, out.prompt_logprobs.len());
    for (id, entries) in &out.prompt_logprobs {
        uint(&mut buf, *id);
        array(&mut buf, entries.len());
        for e in entries {
            match e {
                None => buf.push(NIL),
                Some((tok, v, ids, vals)) => {
                    array(&mut buf, 4);
                    uint(&mut buf, *tok as u64);
                    float(&mut buf, *v);
                    top(&mut buf, ids, vals);
                }
            }
        }
    }
    array(&mut buf, out.free_ids.len());
    for &id in &out.free_ids {
        uint(&mut buf, id);
    }
    map(&mut buf, out.errors.len());
    for (id, msg) in &out.errors {
        uint(&mut buf, *id);
        str(&mut buf, msg);
    }
    buf.push(NIL);
    map(&mut buf, 0);
    map(&mut buf, out.prompt_cache.len());
    for &(id, cached, created) in &out.prompt_cache {
        uint(&mut buf, id);
        array(&mut buf, 2);
        uint(&mut buf, cached as u64);
        uint(&mut buf, created as u64);
    }
    map(&mut buf, out.prompts.len());
    for (id, prompt) in &out.prompts {
        uint(&mut buf, *id);
        array(&mut buf, prompt.len());
        for &t in prompt {
            int(&mut buf, t as i64);
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_list_rows() {
        let out = Output {
            seq_ids: vec![1, 300],
            tokens: vec![vec![5], vec![70000, -1]],
            free_ids: vec![300],
            errors: vec![(9, "x".into())],
            ..Default::default()
        };
        let want: Vec<u8> = vec![
            0x9a, 0x92, 0x01, 0xcd, 0x01, 0x2c, 0x92, 0x05, 0x92, 0xce, 0x00, 0x01, 0x11,
            0x70, 0xff, 0x92, 0xc0, 0xc0, 0x80, 0x91, 0xcd, 0x01, 0x2c, 0x81, 0x09, 0xa1,
            b'x', 0xc0, 0x80, 0x80, 0x80,
        ];
        assert_eq!(encode_output(&out), want);
    }

    #[test]
    fn prompt_cache_usage() {
        let out = Output { prompt_cache: vec![(7, 32, 300)], ..Default::default() };
        let got = encode_output(&out);
        // seq 7 -> [32, 300], before the (empty) prompts.
        assert_eq!(&got[got.len() - 8..], &[0x81, 0x07, 0x92, 0x20, 0xcd, 0x01, 0x2c, 0x80]);
    }

    #[test]
    fn expanded_prompts() {
        let out = Output { prompts: vec![(7, vec![1, 70000])], ..Default::default() };
        let got = encode_output(&out);
        // seq 7 -> [1, 70000], the last field.
        assert_eq!(&got[got.len() - 9..], &[0x81, 0x07, 0x92, 0x01, 0xce, 0x00, 0x01, 0x11, 0x70]);
    }
}
