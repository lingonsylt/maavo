#pragma once
// Conversations as Gemma 4 writes them (tokenizer.chat_template of the GGUF; the template's own logic, no Jinja engine):
//   <bos> <|turn>system\n [<|think|>\n] text <|tool>declaration:...<tool|> <turn|>\n  <|turn>user\n text <turn|>\n  <|turn>model\n reply <turn|>\n
// Reply:  [<|channel>thought\n reasoning <channel|>] text ( <|tool_call>call:NAME{key:value,...}<tool_call|> )*
// Values: <|"|>string<|"|>, numbers, true/false/null, [..], {..}. Thinking is off unless the request turns it on: the prompt then ends with an empty thought channel.
#include "server/chat_format.h"

namespace maavo::gemma4 {

const server::ChatFormat& chat_format();

} // namespace maavo::gemma4
