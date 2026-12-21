//! Journal verification primitives. Callers own the closed files for the duration of verification.

pub mod fixture;
pub mod journal;
pub mod prep;

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

use flate2::bufread::GzDecoder;
use sha2::{Digest, Sha256};

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// The record and journal writers both produce exactly one gzip member.
pub struct ClosedGzip<R: BufRead>(GzDecoder<R>);

impl<R: BufRead> ClosedGzip<R> {
    pub fn new(input: R) -> Self {
        Self(GzDecoder::new(input))
    }
}

impl ClosedGzip<BufReader<File>> {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self::new(BufReader::new(File::open(path)?)))
    }
}

impl<R: BufRead> Read for ClosedGzip<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        let n = self.0.read(output)?;
        if n == 0 && !self.0.get_mut().fill_buf()?.is_empty() {
            return Err(invalid("trailing bytes after gzip member"));
        }
        Ok(n)
    }
}

pub fn sha256(path: &Path) -> io::Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

pub fn require_digest(path: &Path, expected: &str) -> io::Result<()> {
    let actual = sha256(path)?;
    if actual != expected {
        return Err(invalid(format!("SHA-256 mismatch for {}: expected {expected}, got {actual}", path.display())));
    }
    Ok(())
}

struct Exact<R> {
    expected: R,
    offset: u64,
}

impl<R: BufRead> Exact<R> {
    fn new(expected: R) -> Self {
        Self { expected, offset: 0 }
    }

    fn finish(mut self) -> io::Result<u64> {
        if !self.expected.fill_buf()?.is_empty() {
            return Err(invalid(format!("actual stream ended at byte {}", self.offset)));
        }
        Ok(self.offset)
    }
}

impl<R: BufRead> Write for Exact<R> {
    fn write(&mut self, actual: &[u8]) -> io::Result<usize> {
        if actual.is_empty() {
            return Ok(0);
        }
        let expected = self.expected.fill_buf()?;
        let n = expected.len().min(actual.len());
        if n == 0 {
            return Err(invalid(format!("expected stream ended at byte {}", self.offset)));
        }
        if let Some(i) = actual[..n].iter().zip(&expected[..n]).position(|(a, b)| a != b) {
            return Err(invalid(format!("byte mismatch at offset {}", self.offset + i as u64)));
        }
        self.expected.consume(n);
        self.offset += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Compare decompressed files in bounded memory, checking each gzip trailer and EOF.
pub fn compare_gzip(actual: &Path, expected: &Path) -> io::Result<u64> {
    let mut comparison = Exact::new(BufReader::new(ClosedGzip::open(expected)?));
    io::copy(&mut ClosedGzip::open(actual)?, &mut comparison)?;
    comparison.finish()
}

pub mod policy;

#[cfg(test)]
mod tests;
