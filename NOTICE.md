# Third-party data

`data/benchmarks/pglib-v23.07/` contains unmodified files from the IEEE PES Power Grid Library –
Optimal Power Flow (PGLib-OPF) v23.07, https://github.com/power-grid-lib/pglib-opf,
commit `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`. SHA-256 hashes: `SHA256SUMS` in that folder.

- PGLib-OPF benchmark data are licensed under **Creative Commons Attribution 4.0 (CC BY 4.0)**;
  the library's software is under the MIT license. The upstream `LICENSE` file is included unchanged.
- `pglib_opf_case118_ieee.m` and `pglib_opf_case30_ieee.m` derive from the IEEE 118-bus and 30-bus test
  cases (IEEE Common Data Format, archived at the University of Washington Power Systems Test Case
  Archive, Richard D. Christie), as stated in the file headers.
- Changes: none to the files. This project derives operating conditions (load scaling, OPF dispatch)
  from them at run time; derived datasets will carry this attribution.

Project code is under the MIT license (`LICENSE`).
