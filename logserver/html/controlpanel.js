
(function () {
    'use strict';

    const DEFAULT_GENERAL_NOTE = 'Objective mode can be: FullModel/TokenizerOnly/EmbeddingsOnly/FineTune/SentenceEmbeddings';
    const DEFAULT_DATASET_NOTE = 'Sequence mode can be: Packed/Chunk/Truncate';
    const DEFAULT_EPOCH_SETTINGS = [
        { Epoch: 2, LearningRate: 0.0002, Dropout: 0.15, WeightDecay: 0.01 },
        { Epoch: 4, LearningRate: 0.0001, Dropout: 0.01, WeightDecay: 0.01 }
    ];

    let loadedConfigBase = null;
    let loadedFileName = 'config.json';
    let epochUid = 0;
    let controlPanelInitialized = false;
    let helpPopover = null;
    let activeHelpBadge = null;
    let helpTooltipInteractionsBound = false;

    function isObject(value) {
        return !!value && typeof value === 'object' && !Array.isArray(value);
    }

    function deepClone(value) {
        return JSON.parse(JSON.stringify(value));
    }

    function deepMerge(base, override) {
        if (Array.isArray(override)) {
            return deepClone(override);
        }
        if (!isObject(base) || !isObject(override)) {
            return deepClone(override);
        }

        const merged = deepClone(base);
        Object.keys(override).forEach((key) => {
            const nextValue = override[key];
            if (Array.isArray(nextValue)) {
                merged[key] = deepClone(nextValue);
            } else if (isObject(nextValue) && isObject(merged[key])) {
                merged[key] = deepMerge(merged[key], nextValue);
            } else if (isObject(nextValue)) {
                merged[key] = deepClone(nextValue);
            } else {
                merged[key] = nextValue;
            }
        });
        return merged;
    }

    function asNumber(value, fallback) {
        const parsed = Number(value);
        return Number.isFinite(parsed) ? parsed : fallback;
    }

    function numberValue(id, fallback) {
        const element = document.getElementById(id);
        return element ? asNumber(element.value, fallback) : fallback;
    }

    function intValue(id, fallback) {
        return Math.round(numberValue(id, fallback));
    }

    function textValue(id, fallback) {
        const element = document.getElementById(id);
        return element ? String(element.value || '') : fallback;
    }

    function selectedRadioValue(name, fallback) {
        const selected = document.querySelector('input[name="' + name + '"]:checked');
        return selected ? String(selected.value) : fallback;
    }

    function selectedRadioBoolean(name, fallback) {
        return selectedRadioValue(name, fallback ? 'true' : 'false') === 'true';
    }

    function setTextValue(id, value) {
        const element = document.getElementById(id);
        if (element && value !== undefined && value !== null) {
            element.value = String(value);
        }
    }

    function setRangePairValue(id, value) {
        const range = document.getElementById(id);
        if (!range || value === undefined || value === null || !Number.isFinite(Number(value))) {
            return;
        }
        const pair = range.closest('.range-pair');
        const number = pair ? pair.querySelector('input.number') : null;
        range.value = String(value);
        if (number) {
            number.value = String(value);
        }
    }

    function setRadioValue(name, value) {
        const radios = Array.from(document.querySelectorAll('input[name="' + name + '"]'));
        if (!radios.length || value === undefined || value === null) {
            return;
        }
        const wanted = String(value).toLowerCase();
        const matched = radios.find((radio) => String(radio.value).toLowerCase() === wanted);
        if (matched) {
            matched.checked = true;
        }
    }

    function setConfigStatus(message, kind) {
        const status = document.getElementById('configStatus');
        if (!status) {
            return;
        }
        status.textContent = message;
        status.classList.remove('ok', 'error');
        if (kind === 'ok' || kind === 'error') {
            status.classList.add(kind);
        }
    }

    function updateNavConfigDescription(description) {
        const navDesc = document.getElementById('navConfigDesc');
        if (!navDesc) return;
        
        const valueEl = navDesc.querySelector('.config-desc-value');
        if (valueEl) {
            valueEl.textContent = description || 'No config loaded';
            valueEl.title = description || 'No config loaded';
        }
    }

    const LABEL_CONFIG_KEY = {
        general_description: 'General.Description',
        LogLevel: 'General.LogLevel',
        TrainingObjective: 'General.TrainingObjective',
        vocabulary_min_frequency: 'Vocabulary.MinFrequency',
        SequenceMode: 'Dataset.SequenceMode',
        dataset_chunk_len: 'Dataset.ChunkLen',
        dataset_chunk_stride: 'Dataset.ChunkStride',
        embeddings_vocab_size: 'Embeddings.VocabSize',
        embeddings_embed_dim: 'Embeddings.EmbedDim',
        embeddings_max_seq_length: 'Embeddings.MaxSeqLength',
        Activation: 'Embeddings.Activation',
        BroadcastAxis: 'Embeddings.BroadcastAxis',
        transformer_num_heads: 'Transformer.NumHeads',
        transformer_hidden_dim: 'Transformer.HiddenDim',
        transformer_num_layers: 'Transformer.NumLayers',
        UseRoPE: 'Transformer.UseRoPE',
        UsePreNorm: 'Transformer.UsePreNorm',
        UseAbsolutePositionalEncoding: 'Transformer.UseAbsolutePositionalEncoding',
        training_epochs: 'Training.Epochs',
        training_batch_size: 'Training.BatchSize',
        training_micro_batch_size: 'Training.MicroBatchSize',
        training_micro_batch_max_tokens: 'Training.MicroBatchMaxTokens',
        training_learning_rate: 'Training.LearningRate',
        training_weight_decay: 'Training.WeightDecay',
        training_dropout: 'Training.Dropout',
        training_gradient_clip_norm: 'Training.GradientClipNorm',
        training_gradient_acc_steps: 'Training.GradientAccumulationSteps',
        training_validation_split: 'Training.ValidationSplit',
        training_log_every_steps: 'Training.LogEveryNSteps',
        training_save_every_steps: 'Training.SaveEveryNSteps',
        training_ema_span: 'Training.EmaSpan',
        training_loss_scaling: 'Training.LossScaling',
        UseGPUTraining: 'Training.UseGPUTraining',
        UseTrueBatch: 'Training.UseTrueBatch',
        UseGPULoss: 'Training.UseGPULoss',
        IsolateBatchAttention: 'Training.IsolateBatchAttention',
        UseMixedPrecision: 'Training.UseMixedPrecision',
        GPUAutoBatchSize: 'Training.GPUAutoBatchSize',
        Pooling: 'Training.SentenceEmbedding.Pooling',
        Normalize: 'Training.SentenceEmbedding.Normalize',
        sentence_temperature: 'Training.SentenceEmbedding.Temperature',
        SymmetricLoss: 'Training.SentenceEmbedding.SymmetricLoss',
        Enabled: 'Training.EarlyStopping.Enabled',
        Monitor: 'Training.EarlyStopping.Monitor',
        Mode: 'Training.EarlyStopping.Mode',
        early_min_delta: 'Training.EarlyStopping.MinDelta',
        early_patience: 'Training.EarlyStopping.Patience',
        early_min_epochs: 'Training.EarlyStopping.MinEpochs',
        RestoreBestWeights: 'Training.EarlyStopping.RestoreBestWeights'
    };

    function setHelpBadgeTip(badge, tipText) {
        if (!badge || !tipText || typeof tipText !== 'string') {
            return;
        }
        const normalized = tipText.trim();
        if (!normalized) {
            return;
        }
        badge.dataset.tip = normalized;
        badge.title = normalized;
        badge.setAttribute('aria-label', normalized);
    }

    function createHelpBadge(tip) {
        const hint = document.createElement('span');
        hint.className = 'label-help';
        hint.setAttribute('role', 'button');
        hint.setAttribute('tabindex', '0');
        hint.setAttribute('aria-expanded', 'false');
        hint.textContent = '?';
        setHelpBadgeTip(hint, tip);
        return hint;
    }

    function createLabelWithHelp(text, tip) {
        const label = document.createElement('label');
        label.className = 'label-with-help';
        label.textContent = text;
        label.appendChild(createHelpBadge(tip));
        return label;
    }

    function ensureHelpPopover() {
        if (helpPopover) {
            return helpPopover;
        }
        helpPopover = document.createElement('div');
        helpPopover.className = 'help-popover';
        helpPopover.setAttribute('role', 'tooltip');
        helpPopover.hidden = true;
        document.body.appendChild(helpPopover);
        return helpPopover;
    }

    function positionHelpPopover(target) {
        if (!target || !helpPopover || helpPopover.hidden) {
            return;
        }
        const rect = target.getBoundingClientRect();
        const margin = 8;
        const gap = 8;

        // Reset before measuring dynamic size.
        helpPopover.style.left = '0px';
        helpPopover.style.top = '0px';
        const tipRect = helpPopover.getBoundingClientRect();

        let left = rect.left + (rect.width / 2) - (tipRect.width / 2);
        left = Math.max(margin, Math.min(left, window.innerWidth - tipRect.width - margin));

        let top = rect.bottom + gap;
        if (top + tipRect.height > window.innerHeight - margin) {
            top = rect.top - tipRect.height - gap;
        }
        top = Math.max(margin, top);

        helpPopover.style.left = Math.round(left) + 'px';
        helpPopover.style.top = Math.round(top) + 'px';
    }

    function hideHelpPopover() {
        if (activeHelpBadge) {
            activeHelpBadge.setAttribute('aria-expanded', 'false');
        }
        activeHelpBadge = null;
        if (helpPopover) {
            helpPopover.hidden = true;
        }
    }

    function showHelpPopover(target) {
        if (!target) {
            return;
        }
        const tipText = target.dataset.tip || target.title || '';
        if (!tipText) {
            return;
        }
        const popover = ensureHelpPopover();
        popover.textContent = tipText;
        popover.hidden = false;
        activeHelpBadge = target;
        target.setAttribute('aria-expanded', 'true');
        positionHelpPopover(target);
    }

    function toggleHelpPopover(target) {
        if (!target) {
            return;
        }
        if (activeHelpBadge === target && helpPopover && !helpPopover.hidden) {
            hideHelpPopover();
            return;
        }
        if (activeHelpBadge && activeHelpBadge !== target) {
            activeHelpBadge.setAttribute('aria-expanded', 'false');
        }
        showHelpPopover(target);
    }

    function setupHelpTooltipInteractions() {
        if (helpTooltipInteractionsBound) {
            return;
        }
        helpTooltipInteractionsBound = true;

        document.addEventListener('click', (event) => {
            const badge = event.target && event.target.closest ? event.target.closest('.label-help') : null;
            if (badge) {
                event.preventDefault();
                event.stopPropagation();
                toggleHelpPopover(badge);
                return;
            }
            if (helpPopover && !helpPopover.hidden) {
                hideHelpPopover();
            }
        });

        document.addEventListener('keydown', (event) => {
            const target = event.target;
            if ((event.key === 'Enter' || event.key === ' ') &&
                target && target.classList && target.classList.contains('label-help')) {
                event.preventDefault();
                toggleHelpPopover(target);
                return;
            }
            if (event.key === 'Escape') {
                hideHelpPopover();
            }
        });

        window.addEventListener('resize', () => {
            if (activeHelpBadge && helpPopover && !helpPopover.hidden) {
                positionHelpPopover(activeHelpBadge);
            }
        });

        document.addEventListener('scroll', () => {
            if (activeHelpBadge && helpPopover && !helpPopover.hidden) {
                positionHelpPopover(activeHelpBadge);
            }
        }, true);
    }

    function applyDetailedTooltipDescriptions(descriptions) {
        if (!descriptions || typeof descriptions !== 'object') {
            return;
        }
        const badges = document.querySelectorAll('.control > label:first-child .label-help');
        badges.forEach((badge) => {
            const cfgKey = badge.dataset.configKey;
            if (!cfgKey) {
                return;
            }
            const detailed = descriptions[cfgKey];
            if (typeof detailed === 'string' && detailed.trim()) {
                setHelpBadgeTip(badge, detailed);
            }
        });
    }

    async function loadDetailedTooltipDescriptions() {
        const embeddedDescriptions = (window.CONFIG_OPTION_DESCRIPTIONS && typeof window.CONFIG_OPTION_DESCRIPTIONS === 'object')
            ? window.CONFIG_OPTION_DESCRIPTIONS
            : null;

        try {
            const response = await fetch('config_option_descriptions.json', { cache: 'no-store' });
            if (!response.ok) {
                if (embeddedDescriptions) {
                    applyDetailedTooltipDescriptions(embeddedDescriptions);
                }
                return;
            }
            const descriptions = await response.json();
            if (!descriptions || typeof descriptions !== 'object') {
                if (embeddedDescriptions) {
                    applyDetailedTooltipDescriptions(embeddedDescriptions);
                }
                return;
            }
            applyDetailedTooltipDescriptions(descriptions);
        } catch (error) {
            // Keep UI functional if descriptions file is missing or unavailable.
            if (embeddedDescriptions) {
                applyDetailedTooltipDescriptions(embeddedDescriptions);
            }
        }
    }

    function setupFriendlyLabels() {
        const labelMeta = {
            general_description: { text: 'Run Description', tip: 'Short description for this training run and dataset objective.' },
            LogLevel: { text: 'Log Detail Level', tip: 'Controls how much information is written to training logs.' },
            TrainingObjective: { text: 'Training Objective', tip: 'Defines the primary optimization target used in this run.' },
            vocabulary_min_frequency: { text: 'Minimum Token Frequency', tip: 'Ignore tokens that appear fewer times than this threshold.' },
            SequenceMode: { text: 'Sequence Preparation Mode', tip: 'How text is split or packed before feeding the model.' },
            dataset_chunk_len: { text: 'Chunk Length', tip: 'Target token length for each prepared training sequence.' },
            dataset_chunk_stride: { text: 'Chunk Stride', tip: 'Overlap step between generated chunks.' },
            embeddings_vocab_size: { text: 'Vocabulary Size', tip: 'Maximum number of tokens in the tokenizer vocabulary.' },
            embeddings_embed_dim: { text: 'Embedding Dimension', tip: 'Size of token representation vectors.' },
            embeddings_max_seq_length: { text: 'Max. Sequence Length', tip: 'Maximum number of tokens per sample.' },
            Activation: { text: 'Activation Function', tip: 'Non-linear activation used in model layers.' },
            BroadcastAxis: { text: 'Broadcast Axis', tip: 'Axis used when broadcasting embedding operations.' },
            transformer_num_heads: { text: 'Attention Heads', tip: 'Number of attention heads per transformer layer.' },
            transformer_hidden_dim: { text: 'Feed-Forward Hidden Size', tip: 'Hidden width of the transformer feed-forward block.' },
            transformer_num_layers: { text: 'Transformer Layers', tip: 'Total number of stacked transformer blocks.' },
            UseRoPE: { text: 'Use RoPE Positioning', tip: 'Enables Rotary Positional Embeddings for attention.' },
            UsePreNorm: { text: 'Use Pre-Norm Blocks', tip: 'Applies normalization before attention and feed-forward sublayers.' },
            UseAbsolutePositionalEncoding: { text: 'Use Absolute Positional Encoding', tip: 'Adds learnable absolute position embeddings.' },
            training_epochs: { text: 'Epoch Count', tip: 'How many full passes over the training dataset to run.' },
            training_batch_size: { text: 'Batch Size', tip: 'Number of sequences processed per optimizer step.' },
            training_micro_batch_size: { text: 'Micro-Batch Size', tip: 'Sub-batch size processed before accumulation.' },
            training_micro_batch_max_tokens: { text: 'Micro-Batch Max Tokens', tip: 'Upper token budget allowed per micro-batch.' },
            training_learning_rate: { text: 'Learning Rate', tip: 'Base optimizer step size for parameter updates.' },
            training_weight_decay: { text: 'Weight Decay', tip: 'L2 regularization applied during optimization.' },
            training_dropout: { text: 'Dropout Rate', tip: 'Fraction of units randomly dropped during training.' },
            training_gradient_clip_norm: { text: 'Gradient Clip Norm', tip: 'Maximum gradient norm after clipping.' },
            training_gradient_acc_steps: { text: 'Gradient Accumulation Steps', tip: 'Micro-steps accumulated before optimizer update.' },
            training_validation_split: { text: 'Validation Split', tip: 'Portion of data reserved for validation.' },
            training_log_every_steps: { text: 'Log Every N Steps', tip: 'How often to emit training progress entries.' },
            training_save_every_steps: { text: 'Save Every N Steps', tip: 'Checkpoint interval in optimizer steps. 0 disables step-based saves.' },
            training_ema_span: { text: 'EMA Span', tip: 'Smoothing span used by exponential moving average metrics.' },
            training_loss_scaling: { text: 'Loss Scaling', tip: 'Static loss scale used for mixed precision stability.' },
            UseGPUTraining: { text: 'Enable GPU Training', tip: 'Run forward and backward passes on GPU when available.' },
            UseTrueBatch: { text: 'Enable True Batch Mode', tip: 'Keeps full batch semantics instead of strict micro-batch behavior.' },
            UseGPULoss: { text: 'Compute Loss on GPU', tip: 'Calculates the loss function on GPU buffers.' },
            IsolateBatchAttention: { text: 'Isolate Batch Attention', tip: 'Prevents cross-sample interaction during attention.' },
            UseMixedPrecision: { text: 'Enable Mixed Precision', tip: 'Uses reduced precision math to improve speed and memory usage.' },
            GPUAutoBatchSize: { text: 'Auto Batch Size (GPU)', tip: 'Automatically tune batch size based on available GPU memory.' },
            Pooling: { text: 'Sentence Pooling Mode', tip: 'How token embeddings are reduced to a sentence vector.' },
            Normalize: { text: 'Normalize Embeddings', tip: 'Applies vector normalization to sentence embeddings.' },
            sentence_temperature: { text: 'Contrastive Temperature', tip: 'Scaling factor that sharpens or softens similarity logits.' },
            SymmetricLoss: { text: 'Use Symmetric Loss', tip: 'Computes loss in both anchor-to-target and target-to-anchor directions.' },
            Enabled: { text: 'Enable Early Stopping', tip: 'Stops training when the monitored metric no longer improves.' },
            Monitor: { text: 'Monitored Metric', tip: 'Metric used to trigger early stopping decisions.' },
            Mode: { text: 'Improvement Direction', tip: 'Whether lower values (min) or higher values (max) are better.' },
            early_min_delta: { text: 'Minimum Improvement Delta', tip: 'Smallest metric improvement considered meaningful.' },
            early_patience: { text: 'Early Stop Patience', tip: 'Number of unimproved epochs allowed before stopping.' },
            early_min_epochs: { text: 'Minimum Epochs Before Stop', tip: 'Minimum training epochs before early stopping can trigger.' },
            RestoreBestWeights: { text: 'Restore Best Weights', tip: 'Reload the best checkpoint when early stopping triggers.' }
        };

        const labels = document.querySelectorAll('.control > label:first-child');
        labels.forEach((label) => {
            const key = label.getAttribute('for') || label.textContent.trim();
            const meta = labelMeta[key];
            if (!meta) {
                return;
            }
            const existingHelp = label.querySelector('.label-help');
            if (existingHelp) {
                const cfgKey = LABEL_CONFIG_KEY[key];
                if (cfgKey) {
                    existingHelp.dataset.configKey = cfgKey;
                }
                return;
            }
            label.textContent = meta.text;
            label.classList.add('label-with-help');
            const helpBadge = createHelpBadge(meta.tip);
            const cfgKey = LABEL_CONFIG_KEY[key];
            if (cfgKey) {
                helpBadge.dataset.configKey = cfgKey;
            }
            label.appendChild(helpBadge);
        });
    }
    function setupPanelToggle() {
        const toggle = document.getElementById('panelToggle');
        const body = document.getElementById('panelBody');
        if (!toggle || !body) {
            return;
        }
        toggle.addEventListener('click', () => {
            const expanded = toggle.getAttribute('aria-expanded') === 'true';
            toggle.setAttribute('aria-expanded', String(!expanded));
            body.classList.toggle('collapsed', expanded);
        });
    }

    function syncRangePair(target) {
        const pair = target.closest('.range-pair');
        if (!pair) {
            return;
        }
        const range = pair.querySelector('input.range');
        const number = pair.querySelector('input.number');
        if (!range || !number) {
            return;
        }
        if (target.classList.contains('range')) {
            number.value = range.value;
        } else if (target.classList.contains('number')) {
            range.value = number.value;
        }
    }

    function formatBytes(bytes) {
        if (!Number.isFinite(bytes) || bytes <= 0) {
            return '0 B';
        }
        const units = ['B', 'KB', 'MB', 'GB', 'TB'];
        let idx = 0;
        let val = bytes;
        while (val >= 1024 && idx < units.length - 1) {
            val /= 1024;
            idx += 1;
        }
        return val.toFixed(idx > 1 ? 2 : 0) + ' ' + units[idx];
    }

    function updateEstimatedModelStats() {
        const vocabSize = intValue('embeddings_vocab_size', 10000);
        const embedDim = intValue('embeddings_embed_dim', 256);
        const maxSeqLength = intValue('embeddings_max_seq_length', 256);
        const numLayers = intValue('transformer_num_layers', 8);
        const hiddenDim = intValue('transformer_hidden_dim', 768);
        const batchSize = intValue('training_batch_size', 32);
        const useAbsolutePositionalEncoding = selectedRadioBoolean('transformer_use_absolute', false);

        const tokenEmbeddingParams = vocabSize * embedDim;
        const positionalParams = useAbsolutePositionalEncoding ? (maxSeqLength * embedDim) : 0;
        const attentionParamsPerLayer = 4 * embedDim * embedDim;
        const ffnParamsPerLayer = (embedDim * hiddenDim) + (hiddenDim * embedDim) + hiddenDim + embedDim;
        const normParamsPerLayer = 8 * embedDim;
        const transformerParams = numLayers * (attentionParamsPerLayer + ffnParamsPerLayer + normParamsPerLayer);
        const headParams = vocabSize * embedDim;
        const totalParams = Math.round(tokenEmbeddingParams + positionalParams + transformerParams + headParams);

        const fp32Bytes = totalParams * 4;
        const fp16Bytes = totalParams * 2;
        const fullBatchTokens = batchSize * maxSeqLength;

        document.getElementById('sumParams').textContent = totalParams.toLocaleString('en-US');
        document.getElementById('sumFp32').textContent = formatBytes(fp32Bytes);
        document.getElementById('sumFp16').textContent = formatBytes(fp16Bytes);
        document.getElementById('sumTokens').textContent = fullBatchTokens.toLocaleString('en-US');
        document.getElementById('panelSummary').textContent = numLayers + 'L x ' + embedDim + 'd | vocab ' + vocabSize.toLocaleString('en-US') + ' | batch ' + batchSize;
    }

    function buildEpochControl(labelText, tip, field, min, max, step, value) {
        const control = document.createElement('div');
        control.className = 'control';
        control.appendChild(createLabelWithHelp(labelText, tip));

        const pair = document.createElement('div');
        pair.className = 'range-pair';

        const range = document.createElement('input');
        range.type = 'range';
        range.className = 'range';
        range.min = String(min);
        range.max = String(max);
        range.step = String(step);
        range.value = String(value);
        range.setAttribute('data-field', field);

        const number = document.createElement('input');
        number.type = 'number';
        number.className = 'number';
        number.min = String(min);
        number.max = String(max);
        number.step = String(step);
        number.value = String(value);
        number.setAttribute('data-field', field);

        pair.appendChild(range);
        pair.appendChild(number);
        control.appendChild(pair);
        return control;
    }

    function updateEpochUiState() {
        const cards = document.querySelectorAll('.epoch-setting-card');
        cards.forEach((card, index) => {
            const title = card.querySelector('.epoch-title');
            if (title) {
                title.textContent = 'Entry ' + (index + 1);
            }
        });
        const emptyHint = document.getElementById('epochEmptyHint');
        if (emptyHint) {
            emptyHint.classList.toggle('hidden', cards.length > 0);
        }
    }

    function addEpochSettingCard(setting) {
        const values = isObject(setting) ? setting : {};
        const card = document.createElement('div');
        card.className = 'epoch-card epoch-setting-card';
        card.setAttribute('data-epoch-id', String(++epochUid));

        const header = document.createElement('div');
        header.className = 'epoch-header';
        const title = document.createElement('h4');
        title.className = 'epoch-title';
        title.textContent = 'Entry';
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'secondary epoch-remove-btn';
        remove.textContent = 'Remove';
        remove.addEventListener('click', () => {
            card.remove();
            updateEpochUiState();
        });
        header.appendChild(title);
        header.appendChild(remove);

        const grid = document.createElement('div');
        grid.className = 'form-grid';
        grid.appendChild(buildEpochControl('Epoch Trigger', 'Epoch where this override becomes active.', 'Epoch', 1, 100, 1, asNumber(values.Epoch, 1)));
        grid.appendChild(buildEpochControl('Learning Rate', 'Learning rate override for this epoch stage.', 'LearningRate', 0.00001, 0.01, 0.00001, asNumber(values.LearningRate, 0.0002)));
        grid.appendChild(buildEpochControl('Dropout Rate', 'Dropout override for this epoch stage.', 'Dropout', 0, 0.8, 0.01, asNumber(values.Dropout, 0.1)));
        grid.appendChild(buildEpochControl('Weight Decay', 'Weight decay override for this epoch stage.', 'WeightDecay', 0, 0.5, 0.001, asNumber(values.WeightDecay, 0.01)));

        card.appendChild(header);
        card.appendChild(grid);
        document.getElementById('epochSettingsList').appendChild(card);
        updateEpochUiState();
    }

    function setEpochSettings(settings) {
        const list = document.getElementById('epochSettingsList');
        list.innerHTML = '';
        if (Array.isArray(settings) && settings.length) {
            settings.forEach((setting) => addEpochSettingCard(setting));
        } else {
            updateEpochUiState();
        }
    }

    function collectEpochSettings() {
        const cards = Array.from(document.querySelectorAll('.epoch-setting-card'));
        return cards.map((card) => {
            const getField = (field, fallback) => {
                const input = card.querySelector('input.number[data-field="' + field + '"]');
                return input ? asNumber(input.value, fallback) : fallback;
            };
            return {
                Epoch: Math.max(1, Math.round(getField('Epoch', 1))),
                LearningRate: getField('LearningRate', 0.0002),
                Dropout: getField('Dropout', 0.1),
                WeightDecay: getField('WeightDecay', 0.01)
            };
        });
    }
    function applyConfigToForm(config) {
        if (!isObject(config)) {
            return;
        }

        const general = isObject(config.General) ? config.General : {};
        const vocab = isObject(config.Vocabulary) ? config.Vocabulary : {};
        const dataset = isObject(config.Dataset) ? config.Dataset : {};
        const embeddings = isObject(config.Embeddings) ? config.Embeddings : {};
        const transformer = isObject(config.Transformer) ? config.Transformer : {};
        const training = isObject(config.Training) ? config.Training : {};
        const sentence = isObject(training.SentenceEmbedding) ? training.SentenceEmbedding : {};
        const early = isObject(training.EarlyStopping) ? training.EarlyStopping : {};

        setTextValue('general_description', general.Description);
        setRadioValue('general_loglevel', general.LogLevel);
        setRadioValue('general_objective', general.TrainingObjective);

        setRangePairValue('vocabulary_min_frequency', vocab.MinFrequency);

        setRadioValue('dataset_sequence_mode', dataset.SequenceMode);
        setRangePairValue('dataset_chunk_len', dataset.ChunkLen);
        setRangePairValue('dataset_chunk_stride', dataset.ChunkStride);

        setRangePairValue('embeddings_vocab_size', embeddings.VocabSize);
        setRangePairValue('embeddings_embed_dim', embeddings.EmbedDim);
        setRangePairValue('embeddings_max_seq_length', embeddings.MaxSeqLength);
        setRadioValue('embeddings_activation', embeddings.Activation);
        setRadioValue('embeddings_broadcast_axis', embeddings.BroadcastAxis);

        setRangePairValue('transformer_num_heads', transformer.NumHeads);
        setRangePairValue('transformer_hidden_dim', transformer.HiddenDim);
        setRangePairValue('transformer_num_layers', transformer.NumLayers);
        setRadioValue('transformer_use_rope', String(transformer.UseRoPE));
        setRadioValue('transformer_use_pre_norm', String(transformer.UsePreNorm));
        setRadioValue('transformer_use_absolute', String(transformer.UseAbsolutePositionalEncoding));

        setRangePairValue('training_epochs', training.Epochs);
        setRangePairValue('training_batch_size', training.BatchSize);
        setRangePairValue('training_micro_batch_size', training.MicroBatchSize);
        setRangePairValue('training_micro_batch_max_tokens', training.MicroBatchMaxTokens);
        setRangePairValue('training_learning_rate', training.LearningRate);
        setRangePairValue('training_weight_decay', training.WeightDecay);
        setRangePairValue('training_dropout', training.Dropout);
        setRangePairValue('training_gradient_clip_norm', training.GradientClipNorm);
        setRangePairValue('training_gradient_acc_steps', training.GradientAccumulationSteps);
        setRangePairValue('training_validation_split', training.ValidationSplit);
        setRangePairValue('training_log_every_steps', training.LogEveryNSteps);
        setRangePairValue('training_save_every_steps', training.SaveEveryNSteps);
        setRangePairValue('training_ema_span', training.EmaSpan);
        setRangePairValue('training_loss_scaling', training.LossScaling);
        setRadioValue('training_use_gpu', String(training.UseGPUTraining));
        setRadioValue('training_use_true_batch', String(training.UseTrueBatch));
        setRadioValue('training_use_gpu_loss', String(training.UseGPULoss));
        setRadioValue('training_isolate_attention', String(training.IsolateBatchAttention));
        setRadioValue('training_use_mixed_precision', String(training.UseMixedPrecision));
        setRadioValue('training_gpu_auto_batch', String(training.GPUAutoBatchSize));

        setRadioValue('sentence_pooling', sentence.Pooling);
        setRadioValue('sentence_normalize', String(sentence.Normalize));
        setRangePairValue('sentence_temperature', sentence.Temperature);
        setRadioValue('sentence_symmetric_loss', String(sentence.SymmetricLoss));

        setRadioValue('early_enabled', String(early.Enabled));
        setRadioValue('early_monitor', early.Monitor);
        setRadioValue('early_mode', early.Mode);
        setRangePairValue('early_min_delta', early.MinDelta);
        setRangePairValue('early_patience', early.Patience);
        setRangePairValue('early_min_epochs', early.MinEpochs);
        setRadioValue('early_restore_best', String(early.RestoreBestWeights));

        setEpochSettings(Array.isArray(training.EpochSettings) ? training.EpochSettings : []);
        updateEstimatedModelStats();
        
        // Update nav config description
        updateNavConfigDescription(general.Description);
    }

    function buildConfigFromForm() {
        const fallbackGeneralNote = loadedConfigBase && isObject(loadedConfigBase.General) ? loadedConfigBase.General.Note : DEFAULT_GENERAL_NOTE;
        const fallbackDatasetNote = loadedConfigBase && isObject(loadedConfigBase.Dataset) ? loadedConfigBase.Dataset.Note : DEFAULT_DATASET_NOTE;

        return {
            General: {
                Description: textValue('general_description', ''),
                LogLevel: selectedRadioValue('general_loglevel', 'full'),
                Note: typeof fallbackGeneralNote === 'string' ? fallbackGeneralNote : DEFAULT_GENERAL_NOTE,
                TrainingObjective: selectedRadioValue('general_objective', 'SentenceEmbeddings')
            },
            Vocabulary: {
                MinFrequency: intValue('vocabulary_min_frequency', 5)
            },
            Dataset: {
                Note: typeof fallbackDatasetNote === 'string' ? fallbackDatasetNote : DEFAULT_DATASET_NOTE,
                SequenceMode: selectedRadioValue('dataset_sequence_mode', 'Truncate'),
                ChunkLen: intValue('dataset_chunk_len', 256),
                ChunkStride: intValue('dataset_chunk_stride', 128)
            },
            Embeddings: {
                VocabSize: intValue('embeddings_vocab_size', 10000),
                EmbedDim: intValue('embeddings_embed_dim', 256),
                MaxSeqLength: intValue('embeddings_max_seq_length', 256),
                Activation: selectedRadioValue('embeddings_activation', 'actGELU'),
                BroadcastAxis: selectedRadioValue('embeddings_broadcast_axis', 'baRow')
            },
            Transformer: {
                NumHeads: intValue('transformer_num_heads', 8),
                HiddenDim: intValue('transformer_hidden_dim', 768),
                NumLayers: intValue('transformer_num_layers', 8),
                UseRoPE: selectedRadioBoolean('transformer_use_rope', true),
                UsePreNorm: selectedRadioBoolean('transformer_use_pre_norm', true),
                UseAbsolutePositionalEncoding: selectedRadioBoolean('transformer_use_absolute', false)
            },
            Training: {
                Epochs: intValue('training_epochs', 5),
                BatchSize: intValue('training_batch_size', 32),
                MicroBatchSize: intValue('training_micro_batch_size', 8),
                MicroBatchMaxTokens: intValue('training_micro_batch_max_tokens', 1024),
                LearningRate: numberValue('training_learning_rate', 0.0005),
                WeightDecay: numberValue('training_weight_decay', 0.01),
                Dropout: numberValue('training_dropout', 0.1),
                GradientClipNorm: numberValue('training_gradient_clip_norm', 2.0),
                GradientAccumulationSteps: intValue('training_gradient_acc_steps', 2),
                ValidationSplit: numberValue('training_validation_split', 0.15),
                LogEveryNSteps: intValue('training_log_every_steps', 10),
                SaveEveryNSteps: intValue('training_save_every_steps', 0),
                EmaSpan: intValue('training_ema_span', 20),
                UseGPUTraining: selectedRadioBoolean('training_use_gpu', true),
                UseTrueBatch: selectedRadioBoolean('training_use_true_batch', true),
                UseGPULoss: selectedRadioBoolean('training_use_gpu_loss', true),
                IsolateBatchAttention: selectedRadioBoolean('training_isolate_attention', true),
                UseMixedPrecision: selectedRadioBoolean('training_use_mixed_precision', true),
                LossScaling: intValue('training_loss_scaling', 256),
                GPUAutoBatchSize: selectedRadioBoolean('training_gpu_auto_batch', false),
                SentenceEmbedding: {
                    Pooling: selectedRadioValue('sentence_pooling', 'mean'),
                    Normalize: selectedRadioBoolean('sentence_normalize', true),
                    Temperature: numberValue('sentence_temperature', 0.05),
                    SymmetricLoss: selectedRadioBoolean('sentence_symmetric_loss', true)
                },
                EarlyStopping: {
                    Enabled: selectedRadioBoolean('early_enabled', true),
                    Monitor: selectedRadioValue('early_monitor', 'val_loss'),
                    Mode: selectedRadioValue('early_mode', 'min'),
                    MinDelta: numberValue('early_min_delta', 0.01),
                    Patience: intValue('early_patience', 3),
                    MinEpochs: intValue('early_min_epochs', 2),
                    RestoreBestWeights: selectedRadioBoolean('early_restore_best', true)
                },
                EpochSettings: collectEpochSettings()
            }
        };
    }

    function saveCurrentConfig() {
        const nextConfig = buildConfigFromForm();
        const output = loadedConfigBase && isObject(loadedConfigBase) ? deepMerge(loadedConfigBase, nextConfig) : nextConfig;
        const json = JSON.stringify(output, null, 2);
        const blob = new Blob([json], { type: 'application/json' });
        const link = document.createElement('a');
        const url = URL.createObjectURL(blob);
        link.href = url;
        link.download = loadedFileName.toLowerCase().endsWith('.json') ? loadedFileName : 'config.json';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(url);
        setConfigStatus('Config exported to file download.', 'ok');
    }

    function loadConfigFromText(text, sourceName) {
        const parsed = JSON.parse(text);
        if (!isObject(parsed)) {
            throw new Error('Invalid JSON root object.');
        }
        loadedConfigBase = parsed;
        loadedFileName = sourceName || 'config.json';
        applyConfigToForm(parsed);
        setConfigStatus('Loaded ' + loadedFileName + ' successfully.', 'ok');
    }
    function setupConfigActions() {
        const fileInput = document.getElementById('configFileInput');
        const loadButton = document.getElementById('btnLoadConfig');
        const saveButton = document.getElementById('btnSaveConfig');
        const addEpochButton = document.getElementById('btnAddEpochSetting');

        loadButton.addEventListener('click', () => fileInput.click());
        saveButton.addEventListener('click', saveCurrentConfig);
        addEpochButton.addEventListener('click', () => {
            const existing = collectEpochSettings();
            const nextEpoch = existing.length ? Math.max.apply(null, existing.map((x) => x.Epoch)) + 1 : 1;
            addEpochSettingCard({
                Epoch: nextEpoch,
                LearningRate: numberValue('training_learning_rate', 0.0005),
                Dropout: numberValue('training_dropout', 0.1),
                WeightDecay: numberValue('training_weight_decay', 0.01)
            });
        });

        fileInput.addEventListener('change', () => {
            const file = fileInput.files && fileInput.files[0];
            if (!file) {
                return;
            }
            const reader = new FileReader();
            reader.onload = function () {
                try {
                    loadConfigFromText(String(reader.result || ''), file.name);
                } catch (error) {
                    setConfigStatus('Failed to load JSON: ' + error.message, 'error');
                }
            };
            reader.onerror = function () {
                setConfigStatus('Failed to read selected file.', 'error');
            };
            reader.readAsText(file);
            fileInput.value = '';
        });
    }

    function setupInputHandlers() {
        document.addEventListener('input', (event) => {
            const target = event.target;
            if (!target || !target.matches || !target.matches('input')) {
                return;
            }
            syncRangePair(target);
            updateEstimatedModelStats();
        });

        document.addEventListener('change', (event) => {
            const target = event.target;
            if (!target || !target.matches || !target.matches('input')) {
                return;
            }
            updateEstimatedModelStats();
        });
    }

    function initialize() {
        if (controlPanelInitialized) {
            return;
        }
        controlPanelInitialized = true;
        setupPanelToggle();
        setupFriendlyLabels();
        setupHelpTooltipInteractions();
        loadDetailedTooltipDescriptions();
        setupInputHandlers();
        setupConfigActions();
        setEpochSettings(DEFAULT_EPOCH_SETTINGS);
        updateEstimatedModelStats();
        setConfigStatus('No config file loaded yet.', null);
    }

    // Export the initialization function globally for settings-inject.js to call
    window.initializeControlPanel = initialize;

    function initByMode() {
        // Standalone page: settings-inject.js is not present -> initialize directly.
        if (typeof window.SETTINGS_READY === 'undefined') {
            initialize();
            return;
        }

        // Injected mode: initialize only after settings are injected.
        if (window.SETTINGS_READY) {
            initialize();
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', function() {
            // Give settings-inject.js a chance to inject first in embedded mode.
            setTimeout(initByMode, 100);
        });
    } else {
        initByMode();
    }
})();
