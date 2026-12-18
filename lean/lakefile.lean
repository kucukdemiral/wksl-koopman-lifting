import Lake
open Lake DSL

package «wksl_proofs» where
  version := v!"1.0.0"

@[default_target]
lean_lib «WKSLProofs» where
  roots := #[`WKSLProofs]
