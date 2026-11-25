"""Attestation building blocks: TDX quotes, DCAP, NVIDIA NRAS, SEV-SNP and the Tinfoil verifier."""
from .dcap import DcapError, DcapResult, verify_quote
from .nras import GpuResult, NrasError, verify_gpus
from .tdx import QuoteError, TdxQuote, parse_quote

__all__ = [
    "DcapError", "DcapResult", "verify_quote",
    "GpuResult", "NrasError", "verify_gpus",
    "QuoteError", "TdxQuote", "parse_quote",
]
