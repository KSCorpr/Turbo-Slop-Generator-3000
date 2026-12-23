"""SageAttention eligibility, real request routing, persistence and GPU isolation."""
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr
from PIL import Image

from atelier import hardware, registry, sage_attention as sage, settings
from atelier.engine import generate, sdcpp
from atelier.ui import settings_tab

RTX = hardware.Gpu(2, 'RTX 3060', 12, 'ampere', True, '8.6')
PASCAL = hardware.Gpu(0, 'GTX 1080 Ti', 11, 'pascal', False, '6.1')
TURING = hardware.Gpu(1, 'RTX 2080 Ti', 11, 'turing', True, '7.5')
OPTIONS = {'--sage-attn', '--sigmas', '--tokenizer', '--params-backend', '--max-vram',
           '--auto-fit', '--video-frames', '--llm', '--diffusion-fa', '--vae-tiling'}


class SageAttentionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for key in ('MODELS_DIR', 'USERDATA_DIR', 'TMP_DIR', 'BIN_DIR', 'CUSTOM_DIR', 'LORA_DIR', 'OUTPUT_DIR'):
            path = self.root / key
            path.mkdir()
            self.stack.enter_context(patch.object(settings, key, path))
        self.stack.enter_context(patch.object(settings, 'PREFS_FILE', settings.USERDATA_DIR / 'prefs.json'))
        self.stack.enter_context(patch.object(hardware, 'detect_gpus', return_value=(PASCAL, TURING, RTX)))
        self.stack.enter_context(patch.object(hardware, 'detect_ram_gb', return_value=64))
        self.stack.enter_context(patch.object(hardware, 'free_vram_gb', return_value=10.5))
        self.stack.enter_context(patch.object(sdcpp, 'supported_options', return_value=OPTIONS))
        self.stack.enter_context(patch.object(sdcpp, 'binary_help', return_value='--auto-fit on|off --sigmas minimax-h3-image'))
        self.cli = settings.BIN_DIR / 'sd-cli'
        self.cli.touch()
        self.stack.enter_context(patch.object(settings, 'find_sd_cli', return_value=self.cli))
        self.manifest = settings.BIN_DIR / 'engine-manifest.json'
        self.manifest.write_text('{"tag":"master-1217-e3a0da8","archive":"sd-bin-linux-cuda12-x64.zip"}')
        settings.save_prefs({'system_mode': 'auto', 'auto_gpu_index': RTX.index,
                             'gpu_index': RTX.index, 'sage_attention': True})

    def test_reported_compute_capability_overrides_architecture_and_unknowns_are_conservative(self):
        for gpu in (RTX, replace(RTX, arch='unknown'), replace(RTX, compute_cap='')):
            self.assertTrue(sage.gpu_supported(gpu))
        for gpu in (PASCAL, TURING, None, replace(RTX, compute_cap='7.5'),
                    replace(RTX, arch='unknown', compute_cap='invalid'),
                    replace(RTX, arch='apple')):
            self.assertFalse(sage.gpu_supported(gpu))

    def test_cli_support_is_not_enough_for_old_cards_and_mixed_autofit(self):
        self.assertTrue(sage.availability(self.cli, RTX.index)[0])
        for gpu in (PASCAL, TURING):
            self.assertFalse(sage.availability(self.cli, gpu.index)[0])
        self.assertFalse(sage.availability(self.cli, RTX.index, all_gpus=True)[0])
        with patch.object(hardware, 'detect_gpus', return_value=(RTX,)):
            self.assertTrue(sage.availability(self.cli, RTX.index, all_gpus=True)[0])
        with patch.object(sdcpp, 'supported_options', return_value=set()):
            self.assertIn('update.bat', sage.availability(self.cli, RTX.index)[1])
        self.manifest.write_text('{"archive":"sd-bin-win-vulkan-x64.zip"}')
        self.assertFalse(sage.availability(self.cli, RTX.index)[0])

    def test_opt_in_and_low_level_commands_cannot_enable_unsupported_gpu(self):
        self.assertFalse(settings.DEFAULT_PREFS['sage_attention'])
        log = []
        self.assertFalse(sage.requested(self.cli, TURING.index, log=log.append))
        self.assertIn('inactive', log[0])
        with patch.object(sage, 'availability', side_effect=AssertionError('disabled must not probe')):
            self.assertFalse(sage.requested(self.cli, RTX.index, {'sage_attention': False}))
        for gpu in (RTX, TURING, PASCAL):
            req = sdcpp.GenRequest(sage_attn=True, gpu_index=gpu.index, flags={'diffusion_fa': True})
            args = sdcpp.memory_args(self.cli, req)
            self.assertEqual('--sage-attn' in args, gpu == RTX)
            self.assertIn('--diffusion-fa', args)

    def test_every_image_model_passes_sage_in_auto_and_manual_modes_and_records_metadata(self):
        reference = self.root / 'reference.png'
        Image.new('RGB', (32, 32)).save(reference)
        output = settings.OUTPUT_DIR / 'out.png'
        Image.new('RGB', (32, 32)).save(output)
        for model in registry.load_base_models(settings.load_prefs()):
            for comp in model.components:
                path = settings.model_repo_dir(comp.repo) / comp.requested().replace('*', 'fixture')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'fixture')
            for mode in ('auto', 'manual'):
                prefs = settings.load_prefs()
                prefs.update(system_mode=mode, auto_optimize=True,
                             gpu_index=None if mode == 'manual' else RTX.index)
                settings.save_prefs(prefs)
                with self.subTest(model=model.id, mode=mode), \
                     patch.object(sdcpp, 'run') as run, \
                     patch.object(sdcpp, 'collect_outputs', return_value=[output]):
                    generate.generate(model.id, 'A poster', '', model.defaults['steps'], model.defaults['cfg_scale'],
                                      1024, 1024, 42, 1,
                                      ref_image=[reference] if model.defaults.get('requires_reference') else None)
                    self.assertIn('--sage-attn', run.call_args.args[0])
                    self.assertEqual(run.call_args.kwargs['gpu_index'], RTX.index)
                    self.assertTrue(json.loads(output.with_suffix('.json').read_text())['sage_attention'])
                    self.assertIn('SageAttention: enabled', output.with_suffix('.txt').read_text())

    def test_ui_toggle_preserves_auto_mode_and_refreshes_without_overwriting_saved_opt_in(self):
        with gr.Blocks() as demo:
            settings_tab.build_settings_tab()
        toggle = next(b for b in demo.blocks.values() if getattr(b, 'elem_id', '') == 'sage-attention')
        self.assertTrue(toggle.interactive)
        self.assertTrue(toggle.value)
        apply = next(f.fn for f in demo.fns.values() if f.name == 'apply_sage_attention')
        refresh = next(f.fn for f in demo.fns.values() if f.name == 'refresh_sage_support')
        apply(False)
        self.assertEqual(settings.load_prefs()['system_mode'], 'auto')
        apply(True)
        prefs = settings.load_prefs()
        prefs['auto_gpu_index'] = TURING.index
        settings.save_prefs(prefs)
        state = refresh()
        self.assertFalse(state['interactive'])
        self.assertFalse(state['value'])
        self.assertTrue(settings.load_prefs()['sage_attention'])
        with self.assertRaises(gr.Error):
            apply(True)
        self.assertTrue(any(not f.queue and f.name == 'apply_sage_attention' for f in demo.fns.values()))

    def test_cuda_int8_attention_supports_turing_and_orders_after_flash_attn(self):
        from atelier.engine import h3_video

        self.assertFalse(settings.DEFAULT_PREFS['int8_attention'])
        for gpu in (TURING, RTX, replace(TURING, arch='unknown'), replace(TURING, compute_cap='')):
            self.assertTrue(sage.int8_gpu_supported(gpu))
        for gpu in (PASCAL, None, replace(TURING, compute_cap='6.1'),
                    replace(RTX, arch='unknown', compute_cap='invalid'),
                    replace(RTX, arch='apple')):
            self.assertFalse(sage.int8_gpu_supported(gpu))

        # Requires --attn-type flag from sd.cpp PR #2547.
        self.assertFalse(sage.int8_availability(self.cli, TURING.index)[0])
        with patch.object(sdcpp, 'supported_options', return_value=OPTIONS | {'--attn-type', '--flash-attn'}):
            self.assertTrue(sage.int8_availability(self.cli, TURING.index)[0])
            self.assertTrue(sage.int8_availability(self.cli, RTX.index)[0])
            self.assertFalse(sage.int8_availability(self.cli, PASCAL.index)[0])
            # Mixed-GPU auto-fit includes Pascal -> rejected.
            self.assertFalse(sage.int8_availability(self.cli, TURING.index, all_gpus=True)[0])
            with patch.object(hardware, 'detect_gpus', return_value=(TURING, RTX)):
                self.assertTrue(sage.int8_availability(self.cli, TURING.index, all_gpus=True)[0])

            # Must appear AFTER --flash-attn / --diffusion-fa so in-order merging keeps diffusion=int8.
            for gpu in (TURING, RTX, PASCAL):
                req = sdcpp.GenRequest(
                    attn_type='int8', gpu_index=gpu.index,
                    flash_attn_mode='on', flags={'diffusion_fa': True},
                )
                args = sdcpp.memory_args(self.cli, req)
                if gpu in (TURING, RTX):
                    self.assertIn('--attn-type', args)
                    attn_idx = args.index('--attn-type')
                    self.assertEqual(args[attn_idx + 1], 'diffusion=int8')
                    self.assertGreater(attn_idx, args.index('--flash-attn'))
                else:
                    self.assertNotIn('--attn-type', args)

            # DGL script emits attn_type = "int8".
            dgl = h3_video.build_pi_h3_dgl_script(
                model_path=self.root / 'dit.gguf',
                adapter_path=self.root / 'pi.safetensors',
                text_path=self.root / 'llm.gguf',
                vae_path=self.root / 'vae.safetensors',
                audio_vae_path=self.root / 'audio.safetensors',
                output_path=self.root / 'out.mp4',
                prompt='test', width=512, height=512, frames=25, seed=1,
                raw_sigmas=(1.0, 0.5), attn_type='int8',
            )
            self.assertIn('attn_type = "int8"', dgl)
            self.assertNotIn('sage_attn = true', dgl)

            # Settings UI enables INT8 attention on Turing while SageAttention stays disabled.
            settings.save_prefs({'system_mode': 'auto', 'auto_gpu_index': TURING.index,
                                 'gpu_index': TURING.index, 'sage_attention': False, 'int8_attention': False})
            with gr.Blocks() as demo:
                settings_tab.build_settings_tab()
            self.addCleanup(demo.close)
            sage_toggle = next(b for b in demo.blocks.values() if getattr(b, 'elem_id', '') == 'sage-attention')
            int8_toggle = next(b for b in demo.blocks.values() if getattr(b, 'elem_id', '') == 'int8-attention')
            self.assertFalse(sage_toggle.interactive)
            self.assertTrue(int8_toggle.interactive)
            apply_int8 = next(f.fn for f in demo.fns.values() if f.name == 'apply_int8_attention')
            msg = apply_int8(True)
            self.assertIn('INT8', msg)
            self.assertTrue(settings.load_prefs()['int8_attention'])
            self.assertFalse(settings.load_prefs()['sage_attention'])

    def test_segmented_compute_and_master_1293_and_sage_versions(self):
        # SageAttention version recommendation by SM architecture (PR #2663).
        ada = hardware.Gpu(3, 'RTX 4090', 24, 'ada', True, '8.9')
        hopper = hardware.Gpu(4, 'H100', 80, 'hopper', True, '9.0')
        blackwell = hardware.Gpu(5, 'RTX 5090', 32, 'blackwell', True, '12.0')
        self.assertEqual(sage.recommended_sage_version(RTX), 'sage1')
        self.assertEqual(sage.recommended_sage_version(ada), 'sage2++')
        self.assertEqual(sage.recommended_sage_version(hopper), 'sage2')
        self.assertEqual(sage.recommended_sage_version(blackwell), 'sage3')
        self.assertIsNone(sage.recommended_sage_version(TURING))
        self.assertIsNone(sage.recommended_sage_version(PASCAL))
        self.assertIn('sage1', sage.availability(self.cli, RTX.index)[1])

        # segmented_compute_arg validation (normalizes unknown pref values safely to '').
        self.assertEqual(sdcpp.segmented_compute_arg(''), '')
        self.assertEqual(sdcpp.segmented_compute_arg('auto'), 'auto')
        self.assertEqual(sdcpp.segmented_compute_arg('on'), 'on')
        self.assertEqual(sdcpp.segmented_compute_arg('off'), 'off')
        self.assertEqual(sdcpp.segmented_compute_arg('invalid'), '')

        # master-1293+: --disable-segmented-compute was replaced by --segmented-compute;
        # --split-mode must remain suppressed and --segmented-compute forwarded cleanly.
        opts_1293 = (OPTIONS | {'--segmented-compute', '--split-mode', '--attn-type', '--script'})
        with patch.object(sdcpp, 'supported_options', return_value=opts_1293):
            req = sdcpp.GenRequest(
                gpu_index=RTX.index,
                segmented_compute='on',
                attn_type='sage1',
                flags={'diffusion_fa': True},
            )
            args = sdcpp.memory_args(self.cli, req)
            self.assertIn('--segmented-compute', args)
            self.assertEqual(args[args.index('--segmented-compute') + 1], 'on')
            self.assertNotIn('--split-mode', args)
            self.assertIn('--attn-type', args)
            self.assertEqual(args[args.index('--attn-type') + 1], 'diffusion=sage1')

            dgl_cmd = sdcpp.build_dgl_cmd(
                self.cli, self.root / 'test.dgl', auto_fit=True, max_vram='8', segmented_compute='off'
            )
            self.assertIn('--segmented-compute', dgl_cmd)
            self.assertEqual(dgl_cmd[dgl_cmd.index('--segmented-compute') + 1], 'off')

        # engine_build_number parses master-<N>-<sha> cleanly.
        self.manifest.write_text('{"tag":"master-1294-7f53c88","archive":"sd-bin-win-cuda12-x64.zip"}')
        self.assertEqual(sdcpp.engine_build_number(), 1294)

        # Settings UI saves segmented_compute independently without leaving auto mode.
        settings.save_prefs({'system_mode': 'auto', 'auto_gpu_index': RTX.index, 'gpu_index': RTX.index})
        with gr.Blocks() as demo:
            settings_tab.build_settings_tab()
        self.addCleanup(demo.close)
        dd = next(b for b in demo.blocks.values() if getattr(b, 'elem_id', '') == 'settings-segmented-compute')
        self.assertEqual(dd.value, '')
        apply_sc = next(f.fn for f in demo.fns.values() if f.name == 'apply_segmented_compute')
        msg = apply_sc('on')
        self.assertIn('on', msg['value'])
        self.assertEqual(settings.load_prefs()['segmented_compute'], 'on')
        self.assertEqual(settings.load_prefs()['system_mode'], 'auto')

