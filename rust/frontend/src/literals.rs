//! Incremental Markdown and quote shielding for reasoning delimiters.

use icu_properties::{
    CodePointMapData,
    props::{GeneralCategory, GeneralCategoryGroup},
};

pub(crate) fn whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{1c}'..='\u{1f}')
}

fn alphanumeric(character: char) -> bool {
    if character.is_ascii() {
        return character.is_ascii_alphanumeric();
    }
    let category = CodePointMapData::<GeneralCategory>::new().get(character);
    GeneralCategoryGroup::Letter.contains(category)
        || GeneralCategoryGroup::Number.contains(category)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Delimiter {
    start: usize,
    byte: u8,
    width: usize,
}

#[derive(Clone, Default)]
pub(crate) struct LiteralScanner {
    start: usize,
    waiting: Option<(Delimiter, usize)>,
    paragraph_close: Option<(Delimiter, usize)>,
    fence: Option<(u8, usize)>,
    comment: bool,
    line_wait: Option<(usize, usize)>,
}

impl LiteralScanner {
    pub(crate) fn new(start: usize) -> Self {
        Self {
            start,
            ..Self::default()
        }
    }

    fn line_start(&self, text: &str, pos: usize) -> bool {
        let prefix = &text[self.start..pos];
        let indent = prefix.rsplit('\n').next().unwrap_or_default();
        indent.len() <= 3 && indent.bytes().all(|byte| byte == b' ')
    }

    fn line_end(&mut self, text: &str, start: usize, final_chunk: bool) -> Option<usize> {
        let scan = self
            .line_wait
            .filter(|(line, _)| *line == start)
            .map_or(start, |(_, scan)| scan);
        let end = text[scan..].find('\n').map(|offset| scan + offset);
        if end.is_none() && !final_chunk {
            self.line_wait = Some((start, text.len()));
            return None;
        }
        self.line_wait = None;
        Some(end.unwrap_or(text.len()))
    }

    fn delimiter_end(bytes: &[u8], pos: usize, delimiter: u8) -> usize {
        pos + bytes[pos..]
            .iter()
            .take_while(|&&byte| byte == delimiter)
            .count()
    }

    /// Return the end of a literal, the same cursor for ordinary text, or
    /// None when the current span needs another chunk.
    pub(crate) fn end(&mut self, text: &str, pos: usize, final_chunk: bool) -> Option<usize> {
        let bytes = text.as_bytes();
        let tail = &text[pos..];
        let character = tail.chars().next().expect("cursor inside text");
        let byte = bytes[pos];
        let next = pos + character.len_utf8();

        if self.comment {
            if !final_chunk && tail.len() < 3 && "-->".starts_with(tail) {
                return None;
            }
            if tail.starts_with("-->") {
                self.comment = false;
                return Some(pos + 3);
            }
            return Some(next);
        }
        if let Some((delimiter, width)) = self.fence {
            if byte == delimiter && self.line_start(text, pos) {
                let end = Self::delimiter_end(bytes, pos, delimiter);
                if end == bytes.len() && !final_chunk {
                    return None;
                }
                if end - pos >= width {
                    let line_end = self.line_end(text, end, final_chunk)?;
                    if text[end..line_end].chars().all(whitespace) {
                        self.fence = None;
                        return Some(line_end);
                    }
                }
            }
            return Some(next);
        }
        if byte == b'<' {
            if !final_chunk && tail.len() < 4 && "<!--".starts_with(tail) {
                return None;
            }
            if tail.starts_with("<!--") {
                self.comment = true;
                return Some(pos + 4);
            }
        }

        let at_line_start = pos == self.start || (pos > 0 && bytes[pos - 1] == b'\n');
        if (byte == b'>' && self.line_start(text, pos))
            || (at_line_start && matches!(byte, b' ' | b'\t'))
        {
            if byte != b' ' || tail.starts_with("    ") {
                return self.line_end(text, pos, final_chunk);
            }
            if !final_chunk && tail.len() < 4 && tail.bytes().all(|byte| byte == b' ') {
                return None;
            }
        }

        if byte == b'\\' {
            return match text[next..].chars().next() {
                None if !final_chunk => None,
                Some(after) if !alphanumeric(after) && !whitespace(after) => {
                    Some(next + after.len_utf8())
                }
                _ => Some(next),
            };
        }
        if !matches!(byte, b'`' | b'~' | b'"' | b'\'') {
            return Some(pos);
        }
        if byte == b'\''
            && text[..pos]
                .chars()
                .next_back()
                .is_some_and(|before| before == '_' || alphanumeric(before))
        {
            return Some(pos);
        }

        let mut end = next;
        if matches!(byte, b'`' | b'~') {
            end = Self::delimiter_end(bytes, pos, byte);
            if end == bytes.len() && !final_chunk {
                return None;
            }
            if end - pos >= 3 && self.line_start(text, pos) {
                let line_end = self.line_end(text, end, final_chunk)?;
                if byte == b'~' || !text[end..line_end].contains('`') {
                    self.fence = Some((byte, end - pos));
                    return Some(line_end);
                }
            }
            if byte == b'~' {
                return Some(end);
            }
        }

        self.inline_end(
            text,
            Delimiter {
                start: pos,
                byte,
                width: end - pos,
            },
            final_chunk,
        )
    }

    fn inline_end(&mut self, text: &str, key: Delimiter, final_chunk: bool) -> Option<usize> {
        let bytes = text.as_bytes();
        let end = key.start + key.width;
        let quote = matches!(key.byte, b'"' | b'\'');
        let mut scan = self
            .waiting
            .filter(|(delimiter, _)| *delimiter == key)
            .map_or(end, |(_, scan)| scan);
        while scan < bytes.len() {
            if bytes[scan] == b'\n' {
                let mut next = scan + 1;
                while matches!(bytes.get(next), Some(b' ' | b'\t' | b'\r')) {
                    next += 1;
                }
                if next == bytes.len() && !final_chunk {
                    self.waiting = Some((key, scan));
                    return None;
                }
                if bytes.get(next) == Some(&b'\n') {
                    if quote {
                        // A quote after a blank line can still close the example.
                        let close = self
                            .paragraph_close
                            .filter(|(delimiter, _)| *delimiter == key)
                            .map_or(next + 1, |(_, close)| close);
                        let close = text.len() - text[close..].trim_start_matches(whitespace).len();
                        if close == bytes.len() && !final_chunk {
                            self.paragraph_close = Some((key, close));
                            self.waiting = Some((key, scan));
                            return None;
                        }
                        self.paragraph_close = None;
                        if bytes.get(close) == Some(&key.byte) {
                            self.waiting = None;
                            return Some(close + 1);
                        }
                    }
                    self.waiting = None;
                    return Some(end);
                }
            }
            if quote && bytes[scan] == b'\\' {
                let next = scan + 1;
                if let Some(escaped) = text[next..].chars().next() {
                    scan = next + escaped.len_utf8();
                } else if !final_chunk {
                    return None;
                } else {
                    break;
                }
                continue;
            }
            if bytes[scan] == key.byte {
                let close = if key.byte == b'`' {
                    let close = Self::delimiter_end(bytes, scan, key.byte);
                    if close == bytes.len() && !final_chunk {
                        return None;
                    }
                    close
                } else {
                    scan + 1
                };
                if close - scan == key.width {
                    self.waiting = None;
                    return Some(close);
                }
                scan = close;
            } else {
                scan += text[scan..]
                    .chars()
                    .next()
                    .expect("cursor inside text")
                    .len_utf8();
            }
        }
        if !final_chunk {
            self.waiting = Some((key, scan));
            return None;
        }
        self.waiting = None;
        Some(end)
    }
}
