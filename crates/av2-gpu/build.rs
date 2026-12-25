//! Compiles the shaders with glslangValidator (or $GLSLANG) when it is installed,
//! and otherwise uses the SPIR-V that is checked in next to the sources.
use std::{env, fs, path::Path, process::Command};

const SHADERS: [&str; 10] = [
    "inverse_transform",
    "inter",
    "refine",
    "predict",
    "deblock",
    "cdef",
    "ccso",
    "restoration",
    "grain",
    "download",
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let compiler = env::var("GLSLANG").unwrap_or_else(|_| "glslangValidator".into());
    for name in SHADERS {
        let out = Path::new(&env::var("OUT_DIR").unwrap()).join(format!("{name}.spv"));
        let source = format!("shaders/{name}.comp");
        let result = Command::new(&compiler)
            .args(["-V", "--target-env", "vulkan1.3", &source, "-o"])
            .arg(&out)
            .output();
        match result {
            Ok(o) if o.status.success() => {}
            Ok(o) => panic!("{source}:\n{}", String::from_utf8_lossy(&o.stdout)),
            Err(_) => {
                fs::copy(format!("shaders/{name}.spv"), &out).unwrap();
            }
        }
    }
}
