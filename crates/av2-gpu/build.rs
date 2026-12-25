//! Compiles the shaders with glslangValidator (or $GLSLANG) when it is installed,
//! and otherwise uses the SPIR-V that is checked in next to the sources.
use std::{env, fs, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLANG");
    let compiler = env::var("GLSLANG").unwrap_or_else(|_| "glslangValidator".into());
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("inverse_transform.spv");
    let source = "shaders/inverse_transform.comp";
    match Command::new(compiler)
        .args(["-V", "--target-env", "vulkan1.3", source, "-o"])
        .arg(&out)
        .output()
    {
        Ok(o) if o.status.success() => {}
        Ok(o) => panic!("{source}:\n{}", String::from_utf8_lossy(&o.stdout)),
        Err(_) => {
            fs::copy("shaders/inverse_transform.spv", &out).unwrap();
        }
    }
}
