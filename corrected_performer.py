# New independent 2026 diagnostic variant; not historical published source.
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow import keras
import numpy as np
from functools import partial

def gaussian_orthogonal_random_matrix(nb_rows, nb_columns, scaling=1.0):
    matrix = np.random.normal(size=(nb_rows, nb_columns))
    u, _, v = np.linalg.svd(matrix, full_matrices=False)
    matrix = np.dot(u, v)
    return matrix * scaling

def positional_embedding(maxlen, model_size):
    PE = np.zeros((maxlen, model_size))
    for i in range(maxlen):
        for j in range(model_size):
            if j % 2 == 0:
                PE[i, j] = np.sin(i / 10000**(j / model_size))
            else:
                PE[i, j] = np.cos(i / 10000**((j - 1) / model_size))
    PE = tf.constant(PE, dtype=tf.float32)
    return PE

def positional_embedding(maxlen, model_size):
    PE = np.zeros((maxlen, model_size))
    for i in range(maxlen):
        for j in range(model_size):
            if j % 2 == 0:
                PE[i, j] = np.sin(i / 10000**(j / model_size))
            else:
                PE[i, j] = np.cos(i / 10000**((j - 1) / model_size))
    PE = tf.constant(PE, dtype=tf.float32)
    return PE

from positive_random_attention import PositiveRandomAttention as FastAttention

class FeedForwardNetwork(keras.Model):
    def __init__(self, dff_size, model_size):
        super(FeedForwardNetwork, self).__init__()
        self.dense1 = layers.Dense(dff_size, activation='relu')
        self.dense2 = layers.Dense(model_size)
    
    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        return x

class EncoderLayer(layers.Layer):
    def __init__(self, model_size, num_heads, dff_size, rate=0.1):
        super(EncoderLayer, self).__init__()
        self.attention = FastAttention(model_size, num_heads)
        self.ffn = FeedForwardNetwork(dff_size, model_size)
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
    
    def call(self, x, training, mask):
        attn_output = self.attention(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2

class Encoder(keras.Model):
    def __init__(self, num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate=0.1):
        super(Encoder, self).__init__()
        self.model_size = model_size
        self.num_layers = num_layers
        self.embedding = layers.Embedding(vocab_size, model_size)
        self.pos_embedding = positional_embedding(maxlen, model_size)
        self.encoder_layers = [EncoderLayer(model_size, num_heads, dff_size, rate) for _ in range(num_layers)]
        self.dropout = layers.Dropout(rate)
    
    def call(self, x, training, padding_mask):
        x = self.embedding(x) + self.pos_embedding[:tf.shape(x)[1]]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.encoder_layers[i](x, training, padding_mask)
        return x

class DecoderLayer(layers.Layer):
    def __init__(self, model_size, num_heads, dff_size, rate=0.1):
        super(DecoderLayer, self).__init__()
        self.mask_attention = FastAttention(model_size, num_heads, causal=True)
        self.attention = FastAttention(model_size, num_heads)
        self.ffn = FeedForwardNetwork(dff_size, model_size)
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        self.dropout3 = layers.Dropout(rate)
    
    def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
        attn_decoder = self.mask_attention(x, x, x, look_ahead_mask)
        attn_decoder = self.dropout1(attn_decoder, training=training)
        out1 = self.layernorm1(x + attn_decoder)
        attn_encoder_decoder = self.attention(out1, enc_output, enc_output, padding_mask)
        attn_encoder_decoder = self.dropout2(attn_encoder_decoder, training=training)
        out2 = self.layernorm2(out1 + attn_encoder_decoder)
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        out3 = self.layernorm3(out2 + ffn_output)
        return out3

class Decoder(keras.Model):
    def __init__(self, num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate=0.1):
        super(Decoder, self).__init__()
        self.model_size = model_size
        self.num_layers = num_layers
        self.embedding = layers.Embedding(vocab_size, model_size)
        self.pos_embedding = positional_embedding(maxlen, model_size)
        self.decoder_layers = [DecoderLayer(model_size, num_heads, dff_size, rate) for _ in range(num_layers)]
        self.dropout = layers.Dropout(rate)
    
    def call(self, enc_output, x, training, look_ahead_mask, padding_mask):
        x = self.embedding(x) + self.pos_embedding[:tf.shape(x)[1]]
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.decoder_layers[i](x, enc_output, training, look_ahead_mask, padding_mask)
        return x

def create_mask(inp, tar):
    # Preserve historical masking of token zero for matched preprocessing.
    # Causality is handled by prefix scan, not a pairwise mask.
    enc=tf.not_equal(inp,0)
    dec=tf.not_equal(tar,0)
    return enc,dec,dec

class Performer(keras.Model):
    def __init__(self, num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, training=True, rate=0.1):
        super(Performer, self).__init__()
        self.historical_training_default = training
        self.encoder = Encoder(num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate)
        self.decoder = Decoder(num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate)
        self.final_dense = layers.Dense(vocab_size, name='final_output')
    
    def call(self, all_inputs, training=False):
        sources = all_inputs
        targets = all_inputs
        enc_padding_mask, dec_padding_mask, combined_mask = create_mask(sources, targets)
        enc_output = self.encoder(sources, training, enc_padding_mask)
        dec_output = self.decoder(enc_output, targets, training, combined_mask, dec_padding_mask)
        logits = self.final_dense(dec_output)
        return logits

