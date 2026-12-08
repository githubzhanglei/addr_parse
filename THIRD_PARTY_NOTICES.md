# Third-party source

The authors' standalone scripts and fictional examples are supplied under MIT.
The patch in `patches/gtbert_pointer_v2.patch` modifies source distributed by
Jiachen Huang, *Gazetteer and type enhanced Chinese address parsing with efficient
global pointer*, Figshare version 2 (18 April 2025):
https://doi.org/10.6084/m9.figshare.28823981.v2
Source page: https://figshare.com/articles/dataset/GTBERT-Pointer-main_zip/28823981

That source page identifies CC BY 4.0 as its licence:
https://creativecommons.org/licenses/by/4.0/
The upstream source and modified portions retain that attribution and licence;
the MIT licence does not replace upstream rights. Changes include native token
offset alignment, pointer label alignment, configurable model settings, and
support modules used by the released training path. The separate runtime mask
correction in `code/maskfix_wrapper.py` reverses padding-mask polarity.
Unchanged upstream libraries and datasets are not included. Other external
models and resources retain their own licences and access conditions.
