import torch
import numpy as np
import einops

class PositionalEncoder(torch.nn.Module):
    """The positional encoder for sequences.

    Parameters
    ----------
    dim_model : int
        The number of features to output.
    """

    def __init__(self, dim_model, max_wavelength=10000):
        """Initialize the MzEncoder"""
        super().__init__()

        n_sin = int(dim_model / 2)
        n_cos = dim_model - n_sin
        scale = max_wavelength / (2 * np.pi)

        sin_term = scale ** (torch.arange(0, n_sin).float() / (n_sin - 1))
        cos_term = scale ** (torch.arange(0, n_cos).float() / (n_cos - 1))
        self.register_buffer("sin_term", sin_term)
        self.register_buffer("cos_term", cos_term)

    def forward(self, X):
        """Encode positions in a sequence.

        Parameters
        ----------
        X : torch.Tensor of shape (batch_size, n_sequence, n_features)
            The first dimension should be the batch size (i.e. each is one
            peptide) and the second dimension should be the sequence (i.e.
            each should be an amino acid representation).

        Returns
        -------
        torch.Tensor of shape (batch_size, n_sequence, n_features)
            The encoded features for the mass spectra.
        """
        pos = torch.arange(X.shape[1]).type_as(self.sin_term)
        pos = einops.repeat(pos, "n -> b n", b=X.shape[0])
        sin_in = einops.repeat(pos, "b n -> b n f", f=len(self.sin_term))
        cos_in = einops.repeat(pos, "b n -> b n f", f=len(self.cos_term))

        sin_pos = torch.sin(sin_in / self.sin_term)
        cos_pos = torch.cos(cos_in / self.cos_term)
        encoded = torch.cat([sin_pos, cos_pos], axis=2)
        return encoded + X
    

class MassEncoder(torch.nn.Module):
    """Encode mass values using sine and cosine waves.

    Parameters
    ----------
    dim_model : int
        The number of features to output.
    min_wavelength : float
        The minimum wavelength to use.
    max_wavelength : float
        The maximum wavelength to use.
    """

    def __init__(self, dim_model, min_wavelength=0.001, max_wavelength=10000):
        """Initialize the MassEncoder"""
        super().__init__()

        n_sin = int(dim_model / 2)
        n_cos = dim_model - n_sin

        if min_wavelength:
            base = min_wavelength / (2 * np.pi)
            scale = max_wavelength / min_wavelength
        else:
            base = 1
            scale = max_wavelength / (2 * np.pi)

        sin_term = base * scale ** (
            torch.arange(0, n_sin).float() / (n_sin - 1)
        )
        cos_term = base * scale ** (
            torch.arange(0, n_cos).float() / (n_cos - 1)
        )

        self.register_buffer("sin_term", sin_term)
        self.register_buffer("cos_term", cos_term)

    def forward(self, X):
        """Encode m/z values.

        Parameters
        ----------
        X : torch.Tensor of shape (n_masses)
            The masses to embed.

        Returns
        -------
        torch.Tensor of shape (n_masses, dim_model)
            The encoded features for the mass spectra.
        """
        sin_mz = torch.sin(X / self.sin_term)
        cos_mz = torch.cos(X / self.cos_term)
        return torch.cat([sin_mz, cos_mz], axis=-1)
    
class RT_Encoder(torch.nn.Module):
    """Encode retention time using sine and cosine waves with wavelengths optimized for RT range."""

    def __init__(self, dim_model, min_rt=0.0, max_rt=1000.0):
        """
        Initialize the RT_Encoder.

        Parameters
        ----------
        dim_model : int
            The number of features to output.
        min_rt : float
            Minimum possible retention time in your dataset.
        max_rt : float
            Maximum possible retention time in your dataset.
        """
        super().__init__()

        self.min_rt = min_rt
        self.max_rt = max_rt
        self.rt_range = max_rt - min_rt

        n_sin = int(dim_model / 2)
        n_cos = dim_model - n_sin

        min_wavelength = self.rt_range / 100.0  # A small fraction of the range
        max_wavelength = self.rt_range
        
        # Create wavelengths in log space
        log_min = torch.log10(torch.tensor(min_wavelength))
        log_max = torch.log10(torch.tensor(max_wavelength))
        log_wavelengths_sin = torch.linspace(log_min, log_max, n_sin)
        sin_wavelengths = 10 ** log_wavelengths_sin
        
        log_wavelengths_cos = torch.linspace(log_min, log_max, n_cos)
        cos_wavelengths = 10 ** log_wavelengths_cos

        # The term inside sin/cos is (x / wavelength) * 2 * pi to complete a full cycle
        self.register_buffer("sin_term", sin_wavelengths / (2 * np.pi))
        self.register_buffer("cos_term", cos_wavelengths / (2 * np.pi))

    def forward(self, X):
        """
        Encode retention time values.

        Parameters
        ----------
        X : torch.Tensor of shape (n_samples,) or (n_samples, 1)
            The retention times to embed.

        Returns
        -------
        torch.Tensor of shape (n_samples, dim_model)
            The encoded features for the retention times.
        """
        # Ensure X is 2D for broadcasting (n_samples, 1)
        if X.dim() == 1:
            X = X.unsqueeze(1)
            
        # Normalize RT to [0, rt_range] to make encoding consistent
        X_normalized = X - self.min_rt

        sin_rt = torch.sin(X_normalized / self.sin_term)
        cos_rt = torch.cos(X_normalized / self.cos_term)
        
        return torch.cat([sin_rt, cos_rt], axis=-1)

class PeakEncoder(MassEncoder):
    """Encode m/z values in a mass spectrum using sine and cosine waves.

    Parameters
    ----------
    dim_model : int
        The number of features to output.
    dim_intensity : int, optional
        The number of features to use for intensity. The remaining features
        will be used to encode the m/z values.
    min_wavelength : float, optional
        The minimum wavelength to use.
    max_wavelength : float, optional
        The maximum wavelength to use.
    """

    def __init__(
        self,
        dim_model,
        dim_intensity=None,
        min_wavelength=0.001,
        max_wavelength=10000,
    ):
        """Initialize the MzEncoder"""
        self.dim_intensity = dim_intensity
        self.dim_mz = dim_model
        if self.dim_intensity is not None:
            self.dim_mz -= self.dim_intensity

        super().__init__(
            dim_model=self.dim_mz,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )

        if self.dim_intensity is None:
            self.int_encoder = torch.nn.Linear(1, dim_model, bias=False)
        else:
            self.int_encoder = MassEncoder(
                dim_model=dim_intensity,
                min_wavelength=0,
                max_wavelength=1,
            )

    def forward(self, X):
        """Encode m/z values and intensities.

        Note that we expect intensities to fall within the interval [0, 1].

        Parameters
        ----------
        X : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        torch.Tensor of shape (n_spectra, n_peaks, dim_model)
            The encoded features for the mass spectra.
        """
        m_over_z = X[:, :, [0]]
        encoded = super().forward(m_over_z)
        intensity = self.int_encoder(X[:, :, [1]])
        if self.dim_intensity is None:
            return encoded + intensity

        return torch.cat([encoded, intensity], dim=2)

class SpectrumEncoder(torch.nn.Module):
    """A Transformer encoder for input mass spectra.
    Parameters
    ----------
    dim_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : bool, optional
        Use positional encodings m/z values of each peak.
    dim_intensity: int or None, optional
        The number of features to use for encoding peak intensity.
        The remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value.
    """

    def __init__(
        self,
        config,
        max_charge,
        peak_encoder=True,
        dim_intensity=None,
    ):
        """Initialize a SpectrumEncoder"""
        super().__init__()
        self.config = config
        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, self.config.hidden_size))

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                self.config.hidden_size,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, self.config.hidden_size)

        # for precursor embedding
        self.charge_encoder = torch.nn.Embedding(max_charge, self.config.hidden_size)
        self.mass_encoder = MassEncoder(self.config.hidden_size)

        # transformer layers
        layer = torch.nn.TransformerEncoderLayer(
            d_model = self.config.hidden_size, # 768
            nhead = self.config.num_attention_heads, # 12
            dim_feedforward = self.config.intermediate_size, #3072
            batch_first = True,
            dropout = self.config.hidden_dropout_prob, # 0.1
            activation="gelu",
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=self.config.num_hidden_layers, #12
        )

    def forward(self, spectra, spectra_mask, precursor):
        """The forward pass.
        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.
        spectra_mask : The memory mask specifying which elements were padding in spectra
        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        # Concat the [CLS] token mask and the padding mask
        global_token_mask = torch.tensor([[False]] * spectra.shape[0]).type_as(
            spectra_mask
        )
        spectra_mask = torch.cat(
            [global_token_mask, spectra_mask], dim=1
        )
        peaks_embeds = self.peak_encoder(spectra)
        emd_masses = self.mass_encoder(precursor[:, None, [0]])
        emd_charges = self.charge_encoder(precursor[:, 1].int() - 1)

        precursor_emds = emd_masses + emd_charges[:, None, :]
        spec_emds = torch.cat([precursor_emds, peaks_embeds], dim=1)
        out = self.transformer_encoder(
            spec_emds,
            src_key_padding_mask=spectra_mask,
        ) # (n_spectra, n_peaks + 1, dim_model)
        return out, ~spectra_mask, precursor_emds