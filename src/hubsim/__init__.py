"""hubsim: simulation code for "The impact of highly-connected individuals in
the evolution of an epidemic spreading with social-distance restrictions".

The package reproduces the model described in the manuscript's Methodology
section: a discrete-population SIR epidemic on a contact network that
switches structure twice (onset and offset of mobility restrictions), while
tracking infection of a fixed "hub" subset (top decile by degree).

See README.md for how to run the experiments and where assumptions not
specified in the manuscript are documented.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("hubsim")
except PackageNotFoundError:  # running from a source checkout, not installed
    __version__ = "0.0.0+dev"
