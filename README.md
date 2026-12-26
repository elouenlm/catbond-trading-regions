# Cat bond pricing and trading regions

Monte Carlo pricing of catastrophe bonds in a structural model of the insurer. The code computes the lowest spread investors accept, the highest spread the issuer would pay, and the trading region between them.

It covers four contract designs: indemnity or industry index trigger, per occurrence or annual aggregate. They are applied to six tranches of Torrey Pines Re 2024-1 and 2025-1.

![Trading regions by tranche, and region size against bond counts](results/trading_regions.png)

## Run

Requires Python 3 with numpy and scipy, and a C compiler (gcc or clang).

    pip install numpy scipy
    python catbond_mc.py 200000

The argument is the number of paths. 200,000 paths took about one minute on two cores.

To price one tranche with other parameters:

    from catbond_mc import tranche, critical_spreads
    bond = tranche("2024-1 A", c=0.)          # zero cost of capital
    spreads, _ = critical_spreads(bond, 1, 0, M=200_000)   # indemnity, per occurrence

## Files

- `catbond_mc.py`: the model, in one file.
- `results/trading_regions.csv`: spreads and region widths for the 24 cases, 2,000,000 paths.
- `results/contract_contrasts.csv`: paired differences in region width between designs, same runs.
- `results/run_output_200k_paths.txt`: output of the command above.

Spreads and widths are in % over the risk-free rate. Amounts are in USD million.

## Model source

The model and parameters follow Po-Cheng Cho (2026), *Market Distribution and Trading Willingness in the Catastrophe Bond Market*, master's thesis, National Yang Ming Chiao Tung University, advisor Tian-Shyr Dai. The bond counts in the figure come from the same thesis, based on Artemis data. This is an independent implementation.

My own assumptions: monthly time step, 6% cost-of-capital rate, default barrier discounted in years.

The code was written with the help of an AI assistant.
