# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company.


try:
    import habana_frameworks.torch.gpu_migration
except:
    pass

import pytest

# Key in the expected_fail_tests can be an exact node_id or module or directory
def test_in_xfail_dict(test_dict, nodeid):
    for key in test_dict:
        if key.endswith('::') or key.endswith('.py') or key.endswith('/'):
            if nodeid.startswith(key):
                return True
        elif key == nodeid:
            return True

    return False

def get_reason_for_xfail(test_dict, nodeid):
    for key in test_dict:
        if key.endswith('::') or key.endswith('.py') or key.endswith('/'):
            if nodeid.startswith(key):
                return test_dict[key]
        elif key == nodeid:
            return test_dict[key]

    return ""

unit_tests_to_deselect = {
    'https://jira.habana-labs.com/browse/SW-TODO': [
        'tests/unit_tests/data/test_preprocess_data.py::test_preprocess_data_bert',
        'tests/unit_tests/inference/test_modelopt_gpt_model.py::TestModelOptGPTModel::test_load_te_state_dict_pre_hook',
        'tests/unit_tests/dist_checkpointing/',
        'tests/unit_tests/transformer/moe/test_sequential_mlp.py::TestParallelSequentialMLP::test_gpu_forward',
        'tests/unit_tests/transformer/moe/test_token_dispatcher.py::TestAllgatherDispatcher::test_extended_tp_forward_backward',
        'tests/unit_tests/transformer/test_attention.py::TestParallelAttention::test_constructor',
        'tests/unit_tests/transformer/test_mlp.py::TestParallelMLP::test_gpu_forward',
        'tests/unit_tests/transformer/test_rope.py::TestRotaryEmbedding::test_constructor',
        'tests/unit_tests/transformer/test_rope.py::TestRotaryEmbedding::test_gpu_forward',
        'tests/unit_tests/transformer/test_rope.py::TestRotaryEmbedding::test_cpu_forward',
        'tests/unit_tests/transformer/test_transformer_block.py::TestParallelTransformerBlock::test_constructor',
        'tests/unit_tests/fusions/test_torch_softmax.py::TestTorchSoftmax::test_causal_mask_equal_scores',
        'tests/unit_tests/models/test_base_embedding.py::TestBaseEmbedding::test_cpu_forward',
        'tests/unit_tests/models/test_base_embedding.py::TestBaseEmbedding::test_gpu_forward',
        'tests/unit_tests/models/test_gpt_model.py::TestGPTModel::test_constructor',
        'tests/unit_tests/models/test_multimodal_projector.py::TestMultimodalProjector::test_constructor',
        'tests/unit_tests/inference/text_generation_controllers/test_simple_text_generation_controller.py::TestTextGenerationController::test_generate_all_output_tokens_static_batch',
        'tests/unit_tests/test_utils.py::test_check_param_hashes_across_dp_replicas',
        'tests/unit_tests/test_utils.py::test_straggler_detector',
        'tests/unit_tests/transformer/test_spec_customization.py::TestSpecCustomization::test_transformer_block_custom',
    ],
    'https://jira.habana-labs.com/browse/SW-202661': [
        'tests/unit_tests/tensor_parallel/test_random.py::test_checkpoint',
    ],
    'https://jira.habana-labs.com/browse/SW-201766': [
        'tests/unit_tests/pipeline_parallel/test_schedules.py::test_forward_backward_func_without_pipeline_parallel',
        'tests/unit_tests/pipeline_parallel/test_schedules.py::test_forward_backward_func_with_pipeline_parallel',
        'tests/unit_tests/pipeline_parallel/test_schedules.py::test_forward_backward_func_with_interleaving',
    ],
    'https://jira.habana-labs.com/browse/SW-201768': [
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-None]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-9999]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-10000]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-10001]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-19999]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[False-True-20000]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-None]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-9999]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-10000]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-10001]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-19999]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_bucket_sizes[True-True-20000]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_grad_sync[False-True]',
        'tests/unit_tests/distributed/test_param_and_grad_buffer.py::test_grad_sync[True-True]',
    ],
    'https://jira.habana-labs.com/browse/SW-201767': [
        'tests/unit_tests/inference/test_modelopt_gpt_model.py::TestModelOptGPTModel::test_load_te_state_dict_pre_hook',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_constructor',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_set_input_tensor',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_post_process_forward',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_no_post_process_forward',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_no_preprocess_forward',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_state_dict_for_save_checkpoint',
        'tests/unit_tests/models/test_bert_model.py::TestBertModel::test_load_state_dict',
        'tests/unit_tests/models/test_clip_vit_model.py::TestCLIPViTModel::test_constructor',
        'tests/unit_tests/models/test_clip_vit_model.py::TestCLIPViTModel::test_set_input_tensor',
        'tests/unit_tests/models/test_clip_vit_model.py::TestCLIPViTModel::test_forward',
        'tests/unit_tests/models/test_clip_vit_model.py::TestCLIPViTModel::test_save_load',
        'tests/unit_tests/models/test_llava_model.py::TestLLaVAModel::test_constructor',
        'tests/unit_tests/models/test_llava_model.py::TestLLaVAModel::test_set_input_tensor',
        'tests/unit_tests/models/test_llava_model.py::TestLLaVAModel::test_forward',
        'tests/unit_tests/models/test_llava_model.py::TestLLaVAModel::test_save_load',
        'tests/unit_tests/models/test_llava_model.py::TestLLaVAModel::test_freeze',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_constructor',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_set_input_tensor',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_post_process_forward',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_no_post_process_forward',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_no_preprocess_forward',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_state_dict_for_save_checkpoint',
        'tests/unit_tests/models/test_t5_model.py::TestT5Model::test_load_state_dict',
        'tests/unit_tests/transformer/test_spec_customization.py::TestSpecCustomization::test_build_module',
    ],
    'https://jira.habana-labs.com/browse/SW-202748': [
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_allgather_dispatcher[8-1-1]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_allgather_dispatcher[4-2-1]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_allgather_dispatcher[1-1-8]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_allgather_dispatcher[2-1-4]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_allgather_dispatcher[2-2-2]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_a2a_dispatcher[8-1-1]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_a2a_dispatcher[4-2-1]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_a2a_dispatcher[1-1-8]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_a2a_dispatcher[2-1-4]',
        'tests/unit_tests/transformer/moe/test_aux_loss.py::TestAuxLoss::test_a2a_dispatcher[2-2-2]',
    ],
    'https://jira.habana-labs.com/browse/SW-202749': [
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_forward_backward[1-8]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_forward_backward[4-2]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_forward_backward[1-8]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_forward_backward[8-1]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_forward_backward[4-2]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_forward_backward[1-1]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_padding_forward_backward[1-8]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_padding_forward_backward[8-1]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_padding_forward_backward[4-2]',
        'tests/unit_tests/transformer/moe/test_a2a_token_dispatcher.py::TestAlltoAllDispatcher::test_capacity_padding_forward_backward[1-1]',
    ],
    'https://jira.habana-labs.com/browse/SW-202751': [
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp0-tp-pp-dp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp0-tp-dp-pp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp1-tp-pp-dp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp1-tp-dp-pp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp2-tp-pp-dp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp2-tp-dp-pp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp3-tp-pp-dp]',
        'tests/unit_tests/transformer/test_transformer_layer.py::TestParallelTransformerLayer::test_sharded_state_dict[tp_pp3-tp-dp-pp]',
    ],
    'https://jira.habana-labs.com/browse/SW-202752': [
        'tests/unit_tests/transformer/test_retro_attention.py::TestRetroAttention::test_constructor',
        'tests/unit_tests/transformer/test_retro_attention.py::TestRetroAttention::test_gpu_forward',
        'tests/unit_tests/transformer/test_spec_customization.py::TestSpecCustomization::test_sliding_window_attention',
    ],
    'https://jira.habana-labs.com/browse/SW-202755': [
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestParallelGroupedMLP::test_constructor',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestParallelGroupedMLP::test_weight_init_value_the_same',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestParallelGroupedMLP::test_gpu_forward',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestParallelGroupedMLP::test_gpu_forward_with_no_tokens_allocated',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestParallelGroupedMLP::test_gradient_with_no_tokens_allocated',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestTEGroupedMLP::test_constructor',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestTEGroupedMLP::test_gpu_forward_backward',
        'tests/unit_tests/transformer/moe/test_grouped_mlp.py::TestTEGroupedMLP::test_gpu_forward_backward_with_no_tokens_allocated',
        'tests/unit_tests/transformer/moe/test_token_dispatcher.py::TestAllgatherDispatcher::test_extended_tp_forward_backward'
    ],
}


all_xfails_dict = {
        node_id: jira for jira in unit_tests_to_deselect for node_id in unit_tests_to_deselect[jira]}

def pytest_collection_modifyitems(config, items):
    for item in items:
        if test_in_xfail_dict(all_xfails_dict, item.nodeid):
            reason_str = get_reason_for_xfail(all_xfails_dict, item.nodeid)
            xfail_marker = pytest.mark.xfail(run=False, reason=reason_str)
            item.user_properties.append(("xfail", "true"))
            item.add_marker(xfail_marker)
