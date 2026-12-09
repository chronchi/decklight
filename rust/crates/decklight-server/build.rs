use std::{env, fs, path::PathBuf};

fn main() {
    let skill = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../skills/game-analysis");
    println!("cargo:rerun-if-changed={}", skill.display());

    let mut references: Vec<_> = fs::read_dir(skill.join("references"))
        .expect("read game-analysis skill references")
        .map(|entry| entry.expect("read skill reference entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "md"))
        .collect();
    references.sort();

    let mut prompt = String::new();
    for path in std::iter::once(skill.join("SKILL.md")).chain(references) {
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read game-analysis skill text {}: {e}", path.display()));
        prompt.push_str(content.trim_end());
        prompt.push_str("\n\n");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    fs::write(out.join("game-analysis-skill.md"), prompt).expect("write bundled game-analysis skill");
}
