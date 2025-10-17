# Indextts2和1.5的差异

## tts.gpt

- emo_cond_mask_pad
- emo_conditioning_encoder
- emo_perceiver_encoder
- emo_layer
- emovec_layer
- speed_emb

## tts.qwen_emo.model

if use_emo_text

## tts.s2mel

## tts.campplus_model

参数对齐

10s 音频：

spk_inputs:
input_features: torch.Size([1, 499, 160])
attention_mask: torch.Size([1, 499])
spk_cond_emb: torch.Size([1, 499, 1024])
semantic_codec_output: torch.Size([1, 499, 1024])

mel_spectrogram
ref_mel: torch.Size([1, 80, 1000]) shape[2]变化，固定到1000
prompt_condition: torch.Size([1, 861, 512]) shape[1]变化，随输入固定到1000

emo_inputs:
emo_input_features: torch.Size([1, 499, 160])
emo_attention_mask: torch.Size([1, 499]) torch.int32
emo_cond_emb: torch.Size([1, 499, 1024])

## GPT

```bash
UnifiedVoice(
  (cond_mask_pad): ConstantPad1d(padding=(32, 0), value=True)
  (emo_cond_mask_pad): ConstantPad1d(padding=(1, 0), value=True)
  (conditioning_encoder): ConformerEncoder(
    (embed): Conv2dSubsampling2(
      (conv): Sequential(
        (0): Conv2d(1, 512, kernel_size=(3, 3), stride=(2, 2))
        (1): ReLU()
      )
      (out): Sequential(
        (0): Linear(in_features=261632, out_features=512, bias=True)
      )
      (pos_enc): RelPositionalEncoding(
        (dropout): Dropout(p=0.0, inplace=False)
      )
    )
    (after_norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
    (encoders): ModuleList(
      (0-5): 6 x ConformerEncoderLayer(
        (self_attn): RelPositionMultiHeadedAttention(
          (linear_q): Linear(in_features=512, out_features=512, bias=True)
          (linear_k): Linear(in_features=512, out_features=512, bias=True)
          (linear_v): Linear(in_features=512, out_features=512, bias=True)
          (linear_out): Linear(in_features=512, out_features=512, bias=True)
          (dropout): Dropout(p=0.0, inplace=False)
          (linear_pos): Linear(in_features=512, out_features=512, bias=False)
        )
        (feed_forward): PositionwiseFeedForward(
          (w_1): Linear(in_features=512, out_features=2048, bias=True)
          (activation): SiLU()
          (dropout): Dropout(p=0.0, inplace=False)
          (w_2): Linear(in_features=2048, out_features=512, bias=True)
        )
        (conv_module): ConvolutionModule(
          (pointwise_conv1): Conv1d(512, 1024, kernel_size=(1,), stride=(1,))
          (depthwise_conv): Conv1d(512, 512, kernel_size=(15,), stride=(1,), padding=(7,), groups=512)
          (norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
          (pointwise_conv2): Conv1d(512, 512, kernel_size=(1,), stride=(1,))
          (activation): SiLU()
        )
        (norm_ff): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_mha): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_conv): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_final): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (dropout): Dropout(p=0.0, inplace=False)
        (concat_linear): Identity()
      )
    )
  )
  (perceiver_encoder): PerceiverResampler(
    (proj_context): Linear(in_features=512, out_features=1280, bias=True)
    (layers): ModuleList(
      (0-1): 2 x ModuleList(
        (0): Attention(
          (attend): Attend(
            (attn_dropout): Dropout(p=0.0, inplace=False)
          )
          (to_q): Linear(in_features=1280, out_features=512, bias=False)
          (to_kv): Linear(in_features=1280, out_features=1024, bias=False)
          (to_out): Linear(in_features=512, out_features=1280, bias=False)
        )
        (1): Sequential(
          (0): Linear(in_features=1280, out_features=3412, bias=True)
          (1): GEGLU()
          (2): Linear(in_features=1706, out_features=1280, bias=True)
        )
      )
    )
    (norm): RMSNorm()
  )
  (emo_conditioning_encoder): ConformerEncoder(
    (embed): Conv2dSubsampling2(
      (conv): Sequential(
        (0): Conv2d(1, 512, kernel_size=(3, 3), stride=(2, 2))
        (1): ReLU()
      )
      (out): Sequential(
        (0): Linear(in_features=261632, out_features=512, bias=True)
      )
      (pos_enc): RelPositionalEncoding(
        (dropout): Dropout(p=0.0, inplace=False)
      )
    )
    (after_norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
    (encoders): ModuleList(
      (0-3): 4 x ConformerEncoderLayer(
        (self_attn): RelPositionMultiHeadedAttention(
          (linear_q): Linear(in_features=512, out_features=512, bias=True)
          (linear_k): Linear(in_features=512, out_features=512, bias=True)
          (linear_v): Linear(in_features=512, out_features=512, bias=True)
          (linear_out): Linear(in_features=512, out_features=512, bias=True)
          (dropout): Dropout(p=0.0, inplace=False)
          (linear_pos): Linear(in_features=512, out_features=512, bias=False)
        )
        (feed_forward): PositionwiseFeedForward(
          (w_1): Linear(in_features=512, out_features=1024, bias=True)
          (activation): SiLU()
          (dropout): Dropout(p=0.0, inplace=False)
          (w_2): Linear(in_features=1024, out_features=512, bias=True)
        )
        (conv_module): ConvolutionModule(
          (pointwise_conv1): Conv1d(512, 1024, kernel_size=(1,), stride=(1,))
          (depthwise_conv): Conv1d(512, 512, kernel_size=(15,), stride=(1,), padding=(7,), groups=512)
          (norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
          (pointwise_conv2): Conv1d(512, 512, kernel_size=(1,), stride=(1,))
          (activation): SiLU()
        )
        (norm_ff): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_mha): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_conv): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (norm_final): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
        (dropout): Dropout(p=0.0, inplace=False)
        (concat_linear): Identity()
      )
    )
  )
  (emo_perceiver_encoder): PerceiverResampler(
    (proj_context): Linear(in_features=512, out_features=1024, bias=True)
    (layers): ModuleList(
      (0-1): 2 x ModuleList(
        (0): Attention(
          (attend): Attend(
            (attn_dropout): Dropout(p=0.0, inplace=False)
          )
          (to_q): Linear(in_features=1024, out_features=256, bias=False)
          (to_kv): Linear(in_features=1024, out_features=512, bias=False)
          (to_out): Linear(in_features=256, out_features=1024, bias=False)
        )
        (1): Sequential(
          (0): Linear(in_features=1024, out_features=2730, bias=True)
          (1): GEGLU()
          (2): Linear(in_features=1365, out_features=1024, bias=True)
        )
      )
    )
    (norm): RMSNorm()
  )
  (text_embedding): Embedding(12001, 1280)
  (emo_layer): Linear(in_features=1280, out_features=1280, bias=True)
  (emovec_layer): Linear(in_features=1024, out_features=1280, bias=True)
  (mel_embedding): Embedding(8194, 1280)
  (gpt): GPT2Model(
    (drop): Dropout(p=0.1, inplace=False)
    (h): ModuleList(
      (0-23): 24 x GPT2Block(
        (ln_1): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
        (attn): GPT2Attention(
          (c_attn): Conv1D(nf=3840, nx=1280)
          (c_proj): Conv1D(nf=1280, nx=1280)
          (attn_dropout): Dropout(p=0.1, inplace=False)
          (resid_dropout): Dropout(p=0.1, inplace=False)
        )
        (ln_2): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
        (mlp): GPT2MLP(
          (c_fc): Conv1D(nf=5120, nx=1280)
          (c_proj): Conv1D(nf=1280, nx=5120)
          (act): NewGELUActivation()
          (dropout): Dropout(p=0.1, inplace=False)
        )
      )
    )
    (ln_f): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
    (wte): Embedding(8194, 1280)
  )
  (mel_pos_embedding): LearnedPositionEmbeddings(
    (emb): Embedding(1818, 1280)
  )
  (text_pos_embedding): LearnedPositionEmbeddings(
    (emb): Embedding(602, 1280)
  )
  (final_norm): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
  (text_head): Linear(in_features=1280, out_features=12001, bias=True)
  (mel_head): Linear(in_features=1280, out_features=8194, bias=True)
  (speed_emb): Embedding(2, 1280)
  (inference_model): GPT2InferenceModel(
    (transformer): GPT2Model(
      (drop): Dropout(p=0.1, inplace=False)
      (h): ModuleList(
        (0-23): 24 x GPT2Block(
          (ln_1): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
          (attn): GPT2Attention(
            (c_attn): Conv1D(nf=3840, nx=1280)
            (c_proj): Conv1D(nf=1280, nx=1280)
            (attn_dropout): Dropout(p=0.1, inplace=False)
            (resid_dropout): Dropout(p=0.1, inplace=False)
          )
          (ln_2): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
          (mlp): GPT2MLP(
            (c_fc): Conv1D(nf=5120, nx=1280)
            (c_proj): Conv1D(nf=1280, nx=5120)
            (act): NewGELUActivation()
            (dropout): Dropout(p=0.1, inplace=False)
          )
        )
      )
      (ln_f): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
      (wte): Embedding(8194, 1280)
    )
    (text_pos_embedding): LearnedPositionEmbeddings(
      (emb): Embedding(1818, 1280)
    )
    (embeddings): Embedding(8194, 1280)
    (final_norm): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
    (lm_head): Sequential(
      (0): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
      (1): Linear(in_features=1280, out_features=8194, bias=True)
    )
  )
)
```
