#include "gguf.h"
#include "tokenizer.h"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    auto gguf = qasr::GgufFile::open(argv[1]);
    qasr::Tokenizer tok(*gguf);

    std::vector<std::string> cases = {
        "Hello, world!",
        "你好，世界！今天天气真不错。",
        "这是一个中英文混排的测试句子，包含 CUDA、GGUF 和 Transformer 等常见技术名词。",
        "迷你主机 X200——2999元板载32G内存，支持 USB 3.2 与双网口",
        "don't I'm we're you've they'll she'd it's",
        "12345 2026-12-19 3.14159 24G 4K 1080p",
        "<|im_start|>system\n示例上下文 Alice Bob<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n",
        "<|audio_start|><|audio_pad|><|audio_end|>你<timestamp><timestamp>好<timestamp><timestamp>",
        "   multiple   spaces\n\nnewlines\tand tabs!  ",
        "language Chinese<asr_text>张三和 John Smith 讨论了开源语音识别模型。",
    };

    printf("[\n");
    for (size_t i = 0; i < cases.size(); ++i) {
        auto ids = tok.encode(cases[i], true);
        printf("  {\"ids\": [");
        for (size_t j = 0; j < ids.size(); ++j) {
            printf("%s%d", j ? "," : "", ids[j]);
        }
        printf("], \"roundtrip_ok\": %s}%s\n",
               (tok.decode(ids, false) == cases[i]) ? "true" : "false",
               (i + 1 < cases.size()) ? "," : "");
    }
    printf("]\n");
    return 0;
}
