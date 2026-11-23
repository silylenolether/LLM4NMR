# Phase-sensitive JEOL HSQC: mathematical and acquisition basis

The signed processor combines a Fourier reconstruction with the buffer routing
of a specific JEOL pulse program. The following sections derive the channel
rotation, receiver-delay correction, editing sign convention and NUS objective.

## 1. Why the magnitude maps lose the editing

For an ideal crosspeak let its signed transfer amplitude be `a`, with direct
and indirect offsets `w2,w1`. With relaxation envelopes omitted:

```
P(t1,t2) = a exp(+i w1 t1) exp(+i w2 t2)
N(t1,t2) = a exp(-i w1 t1) exp(+i w2 t2)
```

An ordinary complex 2D transform of either channel alone mixes the product
of absorptive line shapes with the product of dispersive line shapes.
Magnitude removes the sign of `a`. States, Haberkorn and Ruben explain the
separate quadrature needed in the two dimensions and the broadening/nonlinearity
of magnitude processing: *J. Magn. Reson.* **48** (1982), 286-292,
pp. 286-288, [author-hosted paper](https://stateslab.org/publications/States-HaberkornJMR1982.pdf).

After direct Fourier transformation and direct phase correction, write
`L2 = A2 + i D2`. Then the equivalent echo/antiecho conversion is

```
C = (P + N)/2                    # direct-complex cosine channel
S = (P - N)/(2i)                 # direct-complex sine channel
U = Re(C) + i Re(S) = (P + conj(N))/2
```

Here `U = a exp(+i w1 t1) A2`; its indirect transform has real part `a A1 A2`.
The conjugation belongs after the direct transform. It is not an F1 pixel
reflection or magnitude operation. Keeler derives both routes in
*Understanding NMR Spectroscopy*, lecture chapter 9, section 9.3.4.2,
pp. 9-17/9-18, [Cambridge PDF](https://www-keeler.ch.cam.ac.uk/lectures/understanding/chapter_9.pdf).
Those two pages were visually inspected. The printed sine-combination line
on p. 9-17 contains an apparent `+` typo: substitution of the exponentials
requires `P-N`; the conjugation derivation on p. 9-18 is consistent.

The original gradient sensitivity-enhancement paper is Kay, Keifer and Saarinen,
*JACS* **114** (1992), 10663-10665,
[DOI 10.1021/ja00052a088](https://doi.org/10.1021/ja00052a088).
Its publisher bibliographic record was verified; the complete main text was
not available through that page. The equations above were checked against the
accessible textbook rather than inferred from that title.

## 2. Our JEOL buffer convention

The embedded `hsqc.jxp` source is the controlling acquisition evidence.
The supported encoding declares `pn_type=y`, complex collection on OBS and IRR,
and an edited `up_down` acquisition. Its pulse program contains

```
phase_2 = ({{0,180},{90,270}}).ystep(180 % 2)
phase_acq = (...).ystep(180 % 2)
grad_d: amplitude {{+grad_d_amp},{-grad_d_amp}}
```

The JEOL *Delta User's Guide* v3.2, pp. 10-40/10-41, explicitly identifies
nested brace lists as separate acquisition buffers, with scan phase changes
independent of buffer routing. It uses this exact two-buffer phase-list form
as its example. See the [complete manufacturer-authored manual, hosted copy](https://www.scribd.com/document/214095106/Delta-Users-Guide),
chapter 10, subsection "Multiple Buffer Acquisition", printed pp. 10-40/10-41
(document pages 290/291). This full-text mirror was checked directly; a
university-hosted copy of this exact manual was not located.

The following is a **derivation for our decoded convention**, not a published
JEOL `pn_to_shr` source-code matrix. Sections 0/1 form `buffer0=R-iI` and
sections 2/3 form `buffer1=R-iI`. The gradient areas satisfy
`gammaH Gd td = gammaC Ge te`; the carbon refocusing pulse before `Ge` reverses
the carbon coherence order from its t1 value. Selecting detected proton
coherence -1 therefore gives t1 order -1 for buffer0 and +1 for buffer1.
For a coherence transfer of order change `dp`, changing the generating pulse
phase by `phi` contributes `exp(-i dp phi)`. Thus buffer1's +90 degree pulse
phase supplies `-i`; normalization is:

```
P = buffer0
N = +i * buffer1
```

The common 180-degree increment of the generating pulse and receiver cancels
for the desired odd-order pathway; adding another alternating-row sign would
move wanted peaks by half the carbon spectral width. A JEOL-authored patent,
[US20060099717A1, description of Fig. 5](https://patents.google.com/patent/US20060099717A1/en),
confirms that `.ystep(180%2)` expresses per-slice phase inversion in this
language. It describes a different pulse sequence and is used only for that
syntax interpretation.

The acquisition's saved processing list places direct FFT before
`pn_to_shr : $(pn_type)`, then phase handling and indirect reconstruction/FFT.
This supports the required conversion stage. A publicly accessible manual
specifying the complete `pn_to_shr` matrix was not found. Therefore channel
rotation and orientation must also pass independent raw-data and synthetic
tests; a generic file named HSQC is insufficient authorization to use them.

## 3. Digital-filter delay is a metadata calculation

`nmrglue` 0.12's `read_parameters` removes every interior space from string
values. For example, `orders='2 28 73'` and `factors='4  2'` become
ambiguous `22873` and `42`. The small `jeol_metadata.py` helper preserves
the original string separators and checks bounded 64-byte parameter records.
The inclusive last parameter index is honored. See the
[reader source](https://github.com/jjhelmus/nmrglue/blob/master/nmrglue/fileio/jeol.py).

The ssNake author's `getJEOLdFilter` interprets `orders` as stage count followed
by FIR lengths, and divides each stage's delay by the remaining decimation
factors. See [specIO.py, getJEOLdFilter](https://raw.githubusercontent.com/smeerten/ssnake/master/src/specIO.py)
(retrieved source lines 588-607). A symmetric FIR with `L` coefficients has
delay `(L-1)/2` at its input sample rate. Converting all stages to final-output
dwell periods gives

```
D = sum_j (L_j - 1) / (2 * product_{k=j..last} factor_k)
  = 27/(2*4*2) + 72/(2*2)
  = 19.6875 dwell periods
```

This example gives the delay introduced by the FIR chain alone.
The JEOL manual's pp. 10-37/10-38 separately discusses phase generated by
dead time, acquisition delay and analog filters. Pulse evolution contributes
as well. Retain any calibrated residual phase explicitly rather than hiding
it inside a rounded point skip.

For the FFT convention `sum x[n] exp(-2*pi*i*k*n/N)`, delaying an FID by `D`
samples multiplies its spectrum by `exp(-2*pi*i*f*D/SW)`. After deleting `s`
startup samples, the remaining FIR correction is
`exp(+2*pi*i*f*(D-s)/SW)`, with `f` measured from the carrier. Store the
delay, skip, phase pivot and slope so the operation can be reversed or compared.

SpinWorks 4.2, p. 32, discusses this shift theorem and warns that JEOL filter
delays vary; its empirical typical value is not a substitute for the above
records. [Author's manual](https://science.umanitoba.ca/chemistry/davinci/SpinWorks/SpinWorks_4.pdf).
JEOL JASON likewise says its detailed group-delay implementation is undisclosed:
[official function description](https://www.jeoljason.com/2023/07/28/nmr-data-processing-in-jason-list-of-all-functions/).
The present implementation should not be represented as an exact clone of
Delta, JASON or Mnova's proprietary correction.

## 4. Multiplicity signs originate in the pulse sequence

For the ideal single-quantum spin-echo model used by Chen et al., the retained
term for an attached-proton count `n` has a `cos(pi*J*T)^n` factor. At `T=1/J`,
this is `(-1)^n`. This is an illustrative editing model, not the complete
response function of every edited HSQC pulse sequence.

Chen, Freedberg and Keire, *J. Magn. Reson.* **251** (2015), 65-70,
[DOI 10.1016/j.jmr.2014.11.011](https://doi.org/10.1016/j.jmr.2014.11.011),
section 2.1, Eq. (1), gives the product-operator editing dependence and
discusses coupling mismatch and cancellation of overlapped opposite-sign
crosspeaks ([open paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6057795/)).
The pulse-angle editing variant described by Parella, Sanchez-Ferrando and
Virgili instead has a retained `cos(beta)^(n-1)` dependence; `beta=180 degrees`
gives `(-1)^(n-1)`. The two ideal expressions give the same relative CH/CH3
versus CH2 sign, with opposite overall convention. Teodor Parella's
[experiment description](https://imserc.northwestern.edu/guide/eNMR/eNMRgrin/ghsqced2d.html)
identifies that variant and its primary reference, *JMR* **126** (1997),
274-277. The full 1997 paper was not inspected, so this expression is cited
to its authors' experiment documentation.

Our embedded JEOL sequence varies a proton pulse using `edit_multiplier`
(2 for `up_down`, 1 for `CH_only`). Therefore this note does not claim that
the simple `cos(pi*J*T)^n` model quantitatively predicts its full response.
Retain `tau=1/(4*j_constant)`, `taug=2*tau`, the editing block and pulse-angle
setting in provenance. Establish the common display sign with a declared
reference, then test the relative sign with independent CH2 and CH/CH3
controls. The editing distinguishes these two classes, not CH from CH3.
Coupling mismatch, finite pulses and opposite-sign overlap remain acquisition
effects, rather than reasons to force a measured peak's sign from a structure.

## 5. NUS reconstruction and quality checks

The phase-sensitive implementation retains both direct quadratures, each
complex in F1, as an array of shape `(F1, F2, 2)`. With a unitary indirect
transform `F`, acquired-index selector `M`, and measured hypercomplex data
`b`, it minimizes the group-L1 objective

```
0.5 * ||M F^-1 z - b||_F^2
    + sum_{k,l} lambda_l * sqrt(abs(z_R[k,l])^2 + abs(z_I[k,l])^2)
```

`R,I` here label the direct quadratures, not the real and imaginary parts
within the indirect-complex number. Each two-component group `v` uses the
proximal map `v * max(1-lambda/||v||_2,0)`, with zero returned for `v=0`.
For a direct phase rotation the pair transforms by an orthogonal 2-by-2
rotation. Its Euclidean norm, data-fit norm and per-column threshold remain
unchanged, so every reconstruction step commutes with that rotation. This
explains the implementation's F2 phase-rotation covariance; separately
thresholding the two components would not have this property.

This group extension is our implementation choice. The scalar-complex
soft-threshold special case preserves complex phase and signed amplitudes.
Stern, Donoho and Hoch derive its relationship to minimum-l1 reconstruction,
*JMR* **188** (2007), 295-300,
section 2, [DOI 10.1016/j.jmr.2007.07.008](https://doi.org/10.1016/j.jmr.2007.07.008).
FISTA accelerates this proximal-gradient iteration; see Beck and Teboulle,
*SIAM J. Imaging Sci.* **2** (2009), 183-202, section 4,
[paper](https://www.ceremade.dauphine.fr/~carlier/FISTA),
[DOI 10.1137/080716542](https://doi.org/10.1137/080716542).
The cited FISTA analysis permits general convex nonsmooth penalties; the
group Euclidean penalty above is one such penalty. Neither the scalar nor
group objective imposes positivity. Here `lambda_l` is a declared fraction
of the largest initial group magnitude in direct column `l`; reconstruction
residuals are evaluated before the final indirect display window.

Our validation requirements are implementation-specific: retain the sampled
grid FFT and multiple reconstruction strengths; measure residuals at acquired
points; keep phase-calibration markers separate from validation controls;
check whole signed profiles, image peaks, coordinates, widths and solvent
streaks. An imaginary indirect trace is normally dispersive, so its norm alone
is not a phasing-error measure.

Real pulse imperfections can produce mixed-phase artifacts even after correct
reconstruction. Mulder, Otten and Scheek demonstrate this for gradient-enhanced
HSQC in *J. Biomol. NMR* **51** (2011), 199-207, Fig. 1 and Table 1,
[open paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3180630/).
Their nitrogen HSQC results motivate checking measured carbon HSQC profiles
for mixed phase.
