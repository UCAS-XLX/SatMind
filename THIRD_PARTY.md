# Third-party components

- The multimodal backbone and region encoder incorporate code from [VideoRefer-VideoLLaMA3](https://github.com/alibaba-damo-academy/PixelRefer/tree/main/VideoRefer/videorefer_videollama3), which builds on [VideoLLaMA3](https://github.com/DAMO-NLP-SG/VideoLLaMA3). Files modified by the SatMind project carry a modification notice in their headers.
- Some model and training utilities also credit [LLaVA](https://github.com/haotian-liu/LLaVA), [FastChat](https://github.com/lm-sys/FastChat), and [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) in their source headers.
- The vision encoder modules retain the Apache 2.0 notices for Qwen, Hugging Face, Google AI, and Alibaba where they appear in the source.
- SatMind imports [Transformers](https://github.com/huggingface/transformers) at runtime. It loads [MemTrack](https://github.com/jiawei-zhou/MemTrack) from a separate checkout.

The [Apache 2.0 text](LICENSE) is included for the upstream code that carries that license. The source headers identify the upstream authors and licenses. External checkpoints and data remain subject to their own terms.
