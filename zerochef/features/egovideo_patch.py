"""Patch that makes the EgoVideo repository usable without flash-attention.

EgoVideo (https://github.com/OpenGVLab/EgoVideo) imports flash-attention unconditionally and
reads its BERT configuration from a path of the authors' cluster. The patch below, applied to the
root of the repository with :func:`apply_patch`, makes three changes:

* flash-attention is optional, and the vision tower is built with its non-fused fallbacks
  (slower, same weights and outputs);
* the BERT configuration is read from the repository itself, and the bert-large-uncased weights
  and tokenizer from the folder in ``$EGOVIDEO_BERT`` when it is set (otherwise from the
  Hugging Face hub); the EgoVideo checkpoint then overwrites the weights;
* the standard ``logging`` module is no longer shadowed by ``from .bert.xbert import *``.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

PATCH = r'''diff --git a/backbone/model/setup_model.py b/backbone/model/setup_model.py
index 4847925..4651b44 100644
--- a/backbone/model/setup_model.py
+++ b/backbone/model/setup_model.py
@@ -140,9 +140,10 @@ def get_vision_model(num_frames=4):
         clip_student_return_interval=1,
         use_checkpoint=False,
         checkpoint_num=40,
-        use_flash_attn=True,
-        use_fused_rmsnorm=True,
-        use_fused_mlp=True,
+        # ZeroChef: no flash_attn (it needs nvcc); the naive fallbacks give the same outputs.
+        use_flash_attn=False,
+        use_fused_rmsnorm=False,
+        use_fused_mlp=False,
         sep_image_video_pos_embed=False,
 
     )
@@ -150,30 +151,30 @@ def get_vision_model(num_frames=4):
     return model
 
 def get_text_model():
-    num_frames = 4
-    config = edict(model)
-    ####text
+    """ZeroChef: no hard-coded cluster paths.
+
+    - BERT config: the one shipped with the repository (`model/bert/config.json`).
+    - bert-large-uncased weights and tokenizer: from $EGOVIDEO_BERT (a local folder) if set.
+      The weights are then overwritten by the EgoVideo checkpoint (load_state_dict);
+      they only build the architecture and the tokenizer vocabulary.
+    """
+    import os
     text_config = edict(TextEncoders[text_enc])
-    text_config_json = '/mnt/petrelfs/peibaoqi/AVION/models/pbq_umt/bert/config.json'
-
-    try:
-        text_encoder, loading_info = BertModel.from_pretrained(
-            text_config.pretrained,
-            config= text_config_json,
-            output_loading_info=True, 
-            local_files_only=True
-        )
-    except:
-        text_encoder, loading_info = BertModel.from_pretrained(
-            text_config.pretrained,
-            config= text_config_json,
-            output_loading_info=True, 
-            local_files_only=False
-        )
-    
-    text_tokenizer = BertTokenizer.from_pretrained(text_config.pretrained, local_files_only=False)
+    here = os.path.dirname(os.path.abspath(__file__))
+    text_config_json = os.path.join(here, 'bert', 'config.json')
+
+    bert_dir = os.environ.get('EGOVIDEO_BERT', text_config.pretrained)
+    local_only = os.path.isdir(bert_dir)
+
+    text_encoder, loading_info = BertModel.from_pretrained(
+        bert_dir,
+        config=text_config_json,
+        output_loading_info=True,
+        local_files_only=local_only,
+    )
+    text_tokenizer = BertTokenizer.from_pretrained(bert_dir, local_files_only=local_only)
 
-    return text_encoder,text_tokenizer
+    return text_encoder, text_tokenizer
 
 class EgoVideoModel(nn.Module):
     def __init__(self,
diff --git a/backbone/model/vision_encoder.py b/backbone/model/vision_encoder.py
index 378e05e..46f23f8 100644
--- a/backbone/model/vision_encoder.py
+++ b/backbone/model/vision_encoder.py
@@ -9,19 +9,29 @@ import torch.utils.checkpoint as checkpoint
 from functools import partial
 from einops import rearrange
 from .pos_embed import get_3d_sincos_pos_embed, get_2d_sincos_pos_embed, get_1d_sincos_pos_embed, interpolate_pos_embed_umtv2
-from .flash_attention_class import FlashAttention
+import logging as _stdlogging   # `from .bert.xbert import *` shadows the name `logging`
+logger = _stdlogging.getLogger(__name__)
 
+# ZeroChef: flash_attn is optional (installing it needs nvcc).
+# The model already has fallbacks (_naive_attn, nn.LayerNorm, Mlp): do not import it
+# at module level, and build with use_flash_attn/use_fused_* = False.
+try:
+    from .flash_attention_class import FlashAttention
+except Exception:
+    FlashAttention = None
+    logger.warning('flash_attn is not installed: using _naive_attn')
 
 try:
     from flash_attn.modules.mlp import FusedMLP
-except:
-    logger.warn(f'FusedMLP of flash_attn is not installed!!!')
-    raise NotImplementedError
+except Exception:
+    FusedMLP = None
+    logger.warning('FusedMLP of flash_attn is not installed!!!')
 
 try:
     from flash_attn.ops.rms_norm import DropoutAddRMSNorm
-except:
-    logger.warn(f'DropoutAddRMSNorm of flash_attn is not installed!!!')
+except Exception:
+    DropoutAddRMSNorm = None
+    logger.warning('DropoutAddRMSNorm of flash_attn is not installed!!!')
 
 
 class CrossAttention(nn.Module):
'''


def apply_patch(repo_dir: str | Path) -> None:
    """Apply :data:`PATCH` to a clone of the EgoVideo repository (needs ``git``).

    Does nothing if the patch is already applied.
    """
    repo_dir = Path(repo_dir)

    def git_apply(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "apply", *args, "-"], cwd=repo_dir, input=PATCH,
                              text=True, capture_output=True)

    if git_apply("--reverse", "--check").returncode == 0:
        print(f"{repo_dir}: patch already applied")
        return
    res = git_apply()
    if res.returncode != 0:
        raise RuntimeError(f"git apply failed in {repo_dir}:\n{res.stderr}")
    print(f"{repo_dir}: patch applied")
