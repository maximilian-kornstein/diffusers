# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from diffusers import LCMScheduler

from ...testing_utils import assert_tensors_close, torch_device


class MarigoldBatchingTesterMixin:
    def test_generator_list_across_batches(self):
        pipe = self.get_pipeline().to(torch_device)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        inputs = self.get_dummy_inputs()
        inputs.update(num_inference_steps=2, output_latent=True)
        inputs["generator"] = self.get_generator(2)
        single = pipe(**inputs).latent

        inputs["image"] = [inputs["image"]] * 3
        inputs["generator"] = [self.get_generator(i) for i in range(3)]
        batched = pipe(**inputs, batch_size=2).latent

        assert_tensors_close(batched[-1:], single)
