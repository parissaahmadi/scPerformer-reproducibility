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

#FastAttention instead of multiHeadattention in transformer --> performer
class FastAttention(layers.Layer):
    def __init__(self, model_size, num_heads, nb_features=None, ortho_scaling=0, kernel_fn=tf.nn.relu, name="Performer"):
        super(FastAttention, self).__init__()
        self.model_size = model_size
        self.num_heads = num_heads
        self.head_size = model_size // num_heads
        self.nb_features = nb_features or int(self.head_size * np.log(self.head_size))
        self.ortho_scaling = ortho_scaling
        self.kernel_fn = kernel_fn
        self.create_projection = partial(gaussian_orthogonal_random_matrix, 
                                         nb_rows=self.head_size, 
                                         nb_columns=self.head_size, 
                                         scaling=self.ortho_scaling)
        self.projection_matrix = tf.Variable(self.create_projection(), trainable=False, dtype=tf.float32)
        self.WQ = layers.Dense(model_size)
        self.WK = layers.Dense(model_size)
        self.WV = layers.Dense(model_size)
        self.dense = layers.Dense(model_size)

    def _apply_kernel(self, x):    
        return tf.matmul(x, self.projection_matrix)

    def _split_heads(self, x):
        batch_size = tf.shape(x)[0]
        x = tf.reshape(x, shape=[batch_size, -1, self.num_heads, self.head_size])
        return tf.transpose(x, perm=[0, 2, 1, 3])
        
    def call(self, query, key, value, mask=None):
        batch_size = tf.shape(query)[0]
        query = self.WQ(query)
        key = self.WK(key)
        value = self.WV(value)
        
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        query = self._apply_kernel(query)
        key = self._apply_kernel(key)
        
        # Compute attention
        qk = tf.matmul(query, key, transpose_b=True)
        dk = tf.cast(query.shape[-1], tf.float32)
        qk /= tf.math.sqrt(dk)
        
        if mask is not None:
            qk += (1 - mask) * -1e9
        
        alpha = tf.nn.softmax(qk, axis=-1)
        context = tf.matmul(alpha, value)
        
        context = tf.transpose(context, perm=[0, 2, 1, 3])
        context = tf.reshape(context, (batch_size, -1, self.model_size))
        output = self.dense(context)
        return output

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
        x = self.embedding(x) + self.pos_embedding
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.encoder_layers[i](x, training, padding_mask)
        return x

class DecoderLayer(layers.Layer):
    def __init__(self, model_size, num_heads, dff_size, rate=0.1):
        super(DecoderLayer, self).__init__()
        self.mask_attention = FastAttention(model_size, num_heads)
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
        x = self.embedding(x) + self.pos_embedding
        x = self.dropout(x, training=training)
        for i in range(self.num_layers):
            x = self.decoder_layers[i](x, enc_output, training, look_ahead_mask, padding_mask)
        return x

def padding_mask(seq):
    mask = tf.cast(tf.math.not_equal(seq, 0), dtype=tf.float32)
    mask = mask[:, tf.newaxis, tf.newaxis, :]
    return mask

def look_ahead_mask(size):
    ahead_mask = tf.linalg.band_part(tf.ones((size, size)), -1, 0)
    ahead_mask = tf.cast(ahead_mask, dtype=tf.float32)
    return ahead_mask

def create_mask(inp, tar):
    enc_padding_mask = padding_mask(inp)
    dec_padding_mask = padding_mask(tar)
    ahead_mask = look_ahead_mask(tf.shape(tar)[1])
    combined_mask = tf.minimum(dec_padding_mask, ahead_mask)
    return enc_padding_mask, dec_padding_mask, combined_mask

class Performer(keras.Model):
    def __init__(self, num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, training=True, rate=0.1):
        super(Performer, self).__init__()
        self.training = training
        self.encoder = Encoder(num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate)
        self.decoder = Decoder(num_layers, model_size, num_heads, dff_size, vocab_size, maxlen, rate)
        self.final_dense = layers.Dense(vocab_size, name='final_output')
    
    def call(self, all_inputs):
        sources = all_inputs
        targets = all_inputs
        enc_padding_mask, dec_padding_mask, combined_mask = create_mask(sources, targets)
        enc_output = self.encoder(sources, self.training, enc_padding_mask)
        dec_output = self.decoder(enc_output, targets, self.training, combined_mask, dec_padding_mask)
        logits = self.final_dense(dec_output)
        return logits

