// Settings injection script - runs BEFORE controlpanel.js to inject HTML first
// This ensures all DOM elements exist before controlpanel.js tries to attach event handlers

// Flag to prevent controlpanel.js from auto-initializing
window.SETTINGS_READY = false;

document.addEventListener('DOMContentLoaded', function() {
    const panelBody = document.getElementById('panelBody');
    if (!panelBody) return;
    
    const settingsHTML = `
        <section class="card section section-span">
            <h3>General</h3>
            <p class="section-note">Local configuration editor. Load and save <span class="text-mono">config.json</span> directly from this page.</p>

            <div class="config-actions">
                <input class="hidden" type="file" id="configFileInput" accept=".json,application/json">
                <button type="button" class="secondary" id="btnLoadConfig">Load Config JSON</button>
                <button type="button" id="btnSaveConfig">Save Config JSON</button>
                <span class="config-status" id="configStatus">No config file loaded yet.</span>
            </div>

            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Estimated Params</div>
                    <div class="summary-value" id="sumParams">--</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Approx Size FP32</div>
                    <div class="summary-value" id="sumFp32">--</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Approx Size FP16</div>
                    <div class="summary-value" id="sumFp16">--</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Tokens / Full Batch</div>
                    <div class="summary-value" id="sumTokens">--</div>
                </div>
            </div>

            <div class="form-grid">
                <div class="control control-wide">
                    <label for="general_description">Description</label>
                    <input class="text-input" type="text" id="general_description" value="Quora Duplicates * Sentence Embedding">
                </div>

                <div class="control">
                    <label>LogLevel</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="general_loglevel" value="full" checked>full</label>
                        <label class="radio-chip"><input type="radio" name="general_loglevel" value="basic">basic</label>
                        <label class="radio-chip"><input type="radio" name="general_loglevel" value="errors">errors</label>
                    </div>
                </div>

                <div class="control">
                    <label>TrainingObjective</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="general_objective" value="SentenceEmbeddings" checked>SentenceEmbeddings</label>
                        <label class="radio-chip"><input type="radio" name="general_objective" value="FullMode">FullMode</label>
                        <label class="radio-chip"><input type="radio" name="general_objective" value="EmbeddingsOnly">EmbeddingsOnly</label>
                        <label class="radio-chip"><input type="radio" name="general_objective" value="PretrainOnly">PretrainOnly</label>
                        <label class="radio-chip"><input type="radio" name="general_objective" value="FineTune">FineTune</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Vocabulary</h3>
            <div class="form-grid">
                <div class="control">
                    <label for="vocabulary_min_frequency">MinFrequency</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="vocabulary_min_frequency" min="1" max="50" step="1" value="5">
                        <input class="number" type="number" min="1" max="50" step="1" value="5">
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Dataset</h3>
            <div class="form-grid">
                <div class="control control-wide">
                    <label>SequenceMode</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="dataset_sequence_mode" value="Truncate" checked>Truncate</label>
                        <label class="radio-chip"><input type="radio" name="dataset_sequence_mode" value="Chunk">Chunk</label>
                        <label class="radio-chip"><input type="radio" name="dataset_sequence_mode" value="Packed">Packed</label>
                    </div>
                </div>

                <div class="control">
                    <label for="dataset_chunk_len">ChunkLen</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="dataset_chunk_len" min="32" max="2048" step="32" value="256">
                        <input class="number" type="number" min="32" max="2048" step="32" value="256">
                    </div>
                </div>

                <div class="control">
                    <label for="dataset_chunk_stride">ChunkStride</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="dataset_chunk_stride" min="16" max="1024" step="16" value="128">
                        <input class="number" type="number" min="16" max="1024" step="16" value="128">
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Embeddings</h3>
            <div class="form-grid">
                <div class="control">
                    <label for="embeddings_vocab_size">VocabSize</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="embeddings_vocab_size" min="1000" max="200000" step="1000" value="10000">
                        <input class="number" type="number" min="1000" max="200000" step="1000" value="10000">
                    </div>
                </div>

                <div class="control">
                    <label for="embeddings_embed_dim">EmbedDim</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="embeddings_embed_dim" min="64" max="2048" step="64" value="256">
                        <input class="number" type="number" min="64" max="2048" step="64" value="256">
                    </div>
                </div>

                <div class="control">
                    <label for="embeddings_max_seq_length">MaxSeqLength</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="embeddings_max_seq_length" min="64" max="4096" step="64" value="256">
                        <input class="number" type="number" min="64" max="4096" step="64" value="256">
                    </div>
                </div>

                <div class="control">
                    <label>Activation</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="embeddings_activation" value="actGELU" checked>actGELU</label>
                        <label class="radio-chip"><input type="radio" name="embeddings_activation" value="actSiLU">actSiLU</label>
                        <label class="radio-chip"><input type="radio" name="embeddings_activation" value="actReLU">actReLU</label>
                    </div>
                </div>

                <div class="control">
                    <label>BroadcastAxis</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="embeddings_broadcast_axis" value="baRow" checked>baRow</label>
                        <label class="radio-chip"><input type="radio" name="embeddings_broadcast_axis" value="baCol">baCol</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Transformer</h3>
            <div class="form-grid">
                <div class="control">
                    <label for="transformer_num_heads">NumHeads</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="transformer_num_heads" min="1" max="32" step="1" value="8">
                        <input class="number" type="number" min="1" max="32" step="1" value="8">
                    </div>
                </div>

                <div class="control">
                    <label for="transformer_hidden_dim">HiddenDim</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="transformer_hidden_dim" min="128" max="4096" step="64" value="768">
                        <input class="number" type="number" min="128" max="4096" step="64" value="768">
                    </div>
                </div>

                <div class="control">
                    <label for="transformer_num_layers">NumLayers</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="transformer_num_layers" min="1" max="64" step="1" value="8">
                        <input class="number" type="number" min="1" max="64" step="1" value="8">
                    </div>
                </div>

                <div class="control">
                    <label>UseRoPE</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="transformer_use_rope" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="transformer_use_rope" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>UsePreNorm</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="transformer_use_pre_norm" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="transformer_use_pre_norm" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>UseAbsolutePositionalEncoding</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="transformer_use_absolute" value="true">true</label>
                        <label class="radio-chip"><input type="radio" name="transformer_use_absolute" value="false" checked>false</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section section-span">
            <h3>Training</h3>
            <div class="form-grid">
                <div class="control">
                    <label for="training_epochs">Epochs</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_epochs" min="1" max="100" step="1" value="5">
                        <input class="number" type="number" min="1" max="100" step="1" value="5">
                    </div>
                </div>

                <div class="control">
                    <label for="training_batch_size">BatchSize</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_batch_size" min="1" max="512" step="1" value="32">
                        <input class="number" type="number" min="1" max="512" step="1" value="32">
                    </div>
                </div>

                <div class="control">
                    <label for="training_micro_batch_size">MicroBatchSize</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_micro_batch_size" min="1" max="128" step="1" value="8">
                        <input class="number" type="number" min="1" max="128" step="1" value="8">
                    </div>
                </div>

                <div class="control">
                    <label for="training_micro_batch_max_tokens">MicroBatchMaxTokens</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_micro_batch_max_tokens" min="64" max="32768" step="64" value="1024">
                        <input class="number" type="number" min="64" max="32768" step="64" value="1024">
                    </div>
                </div>

                <div class="control">
                    <label for="training_learning_rate">LearningRate</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_learning_rate" min="0.00001" max="0.01" step="0.00001" value="0.0005">
                        <input class="number" type="number" min="0.00001" max="0.01" step="0.00001" value="0.0005">
                    </div>
                </div>

                <div class="control">
                    <label for="training_weight_decay">WeightDecay</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_weight_decay" min="0" max="0.5" step="0.001" value="0.01">
                        <input class="number" type="number" min="0" max="0.5" step="0.001" value="0.01">
                    </div>
                </div>

                <div class="control">
                    <label for="training_dropout">Dropout</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_dropout" min="0" max="0.8" step="0.01" value="0.1">
                        <input class="number" type="number" min="0" max="0.8" step="0.01" value="0.1">
                    </div>
                </div>

                <div class="control">
                    <label for="training_gradient_clip_norm">GradientClipNorm</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_gradient_clip_norm" min="0" max="20" step="0.1" value="2">
                        <input class="number" type="number" min="0" max="20" step="0.1" value="2">
                    </div>
                </div>

                <div class="control">
                    <label for="training_gradient_acc_steps">GradientAccumulationSteps</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_gradient_acc_steps" min="1" max="64" step="1" value="2">
                        <input class="number" type="number" min="1" max="64" step="1" value="2">
                    </div>
                </div>

                <div class="control">
                    <label for="training_validation_split">ValidationSplit</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_validation_split" min="0" max="0.5" step="0.01" value="0.15">
                        <input class="number" type="number" min="0" max="0.5" step="0.01" value="0.15">
                    </div>
                </div>

                <div class="control">
                    <label for="training_log_every_steps">LogEveryNSteps</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_log_every_steps" min="1" max="1000" step="1" value="10">
                        <input class="number" type="number" min="1" max="1000" step="1" value="10">
                    </div>
                </div>

                <div class="control">
                    <label for="training_save_every_steps">SaveEveryNSteps</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_save_every_steps" min="0" max="10000" step="10" value="0">
                        <input class="number" type="number" min="0" max="10000" step="10" value="0">
                    </div>
                </div>

                <div class="control">
                    <label for="training_ema_span">EmaSpan</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_ema_span" min="1" max="500" step="1" value="20">
                        <input class="number" type="number" min="1" max="500" step="1" value="20">
                    </div>
                </div>

                <div class="control">
                    <label for="training_loss_scaling">LossScaling</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="training_loss_scaling" min="1" max="4096" step="1" value="256">
                        <input class="number" type="number" min="1" max="4096" step="1" value="256">
                    </div>
                </div>

                <div class="control">
                    <label>UseGPUTraining</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_use_gpu" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="training_use_gpu" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>UseTrueBatch</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_use_true_batch" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="training_use_true_batch" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>UseGPULoss</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_use_gpu_loss" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="training_use_gpu_loss" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>IsolateBatchAttention</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_isolate_attention" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="training_isolate_attention" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>UseMixedPrecision</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_use_mixed_precision" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="training_use_mixed_precision" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>GPUAutoBatchSize</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="training_gpu_auto_batch" value="true">true</label>
                        <label class="radio-chip"><input type="radio" name="training_gpu_auto_batch" value="false" checked>false</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Training: Sentence Embedding</h3>
            <div class="form-grid">
                <div class="control">
                    <label>Pooling</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="sentence_pooling" value="mean" checked>mean</label>
                        <label class="radio-chip"><input type="radio" name="sentence_pooling" value="max">max</label>
                        <label class="radio-chip"><input type="radio" name="sentence_pooling" value="cls">cls</label>
                    </div>
                </div>

                <div class="control">
                    <label>Normalize</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="sentence_normalize" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="sentence_normalize" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label for="sentence_temperature">Temperature</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="sentence_temperature" min="0.01" max="1" step="0.01" value="0.05">
                        <input class="number" type="number" min="0.01" max="1" step="0.01" value="0.05">
                    </div>
                </div>

                <div class="control">
                    <label>SymmetricLoss</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="sentence_symmetric_loss" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="sentence_symmetric_loss" value="false">false</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section">
            <h3>Training: Early Stopping</h3>
            <div class="form-grid">
                <div class="control">
                    <label>Enabled</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="early_enabled" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="early_enabled" value="false">false</label>
                    </div>
                </div>

                <div class="control">
                    <label>Monitor</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="early_monitor" value="val_loss" checked>val_loss</label>
                        <label class="radio-chip"><input type="radio" name="early_monitor" value="train_loss">train_loss</label>
                        <label class="radio-chip"><input type="radio" name="early_monitor" value="val_accuracy">val_accuracy</label>
                    </div>
                </div>

                <div class="control">
                    <label>Mode</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="early_mode" value="min" checked>min</label>
                        <label class="radio-chip"><input type="radio" name="early_mode" value="max">max</label>
                    </div>
                </div>

                <div class="control">
                    <label for="early_min_delta">MinDelta</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="early_min_delta" min="0" max="1" step="0.001" value="0.01">
                        <input class="number" type="number" min="0" max="1" step="0.001" value="0.01">
                    </div>
                </div>

                <div class="control">
                    <label for="early_patience">Patience</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="early_patience" min="1" max="50" step="1" value="3">
                        <input class="number" type="number" min="1" max="50" step="1" value="3">
                    </div>
                </div>

                <div class="control">
                    <label for="early_min_epochs">MinEpochs</label>
                    <div class="range-pair">
                        <input class="range" type="range" id="early_min_epochs" min="1" max="20" step="1" value="2">
                        <input class="number" type="number" min="1" max="20" step="1" value="2">
                    </div>
                </div>

                <div class="control">
                    <label>RestoreBestWeights</label>
                    <div class="radio-group">
                        <label class="radio-chip"><input type="radio" name="early_restore_best" value="true" checked>true</label>
                        <label class="radio-chip"><input type="radio" name="early_restore_best" value="false">false</label>
                    </div>
                </div>
            </div>
        </section>

        <section class="card section section-span">
            <h3>Training: Epoch Settings</h3>
            <p class="section-note">Optional per-epoch overrides. Add or remove entries as needed.</p>
            <div class="epoch-settings-list" id="epochSettingsList"></div>
            <p class="epoch-empty text-muted text-small hidden" id="epochEmptyHint">No epoch overrides configured.</p>
            <div class="epoch-actions">
                <button type="button" class="secondary" id="btnAddEpochSetting">Add Epoch Setting</button>
            </div>
        </section>
    `;
    
    // Inject the HTML
    panelBody.innerHTML = settingsHTML;
    
    // Signal that settings are ready
    window.SETTINGS_READY = true;
    
    // Trigger controlpanel initialization if it's waiting
    if (window.initializeControlPanel) {
        window.initializeControlPanel();
    }
});
