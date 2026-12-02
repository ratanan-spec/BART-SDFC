#!/usr/bin/env python3
"""Report versions without changing packages or user environment."""
import importlib.metadata as md
import json
import platform
packages=['pymc','pymc-bart','arviz','numpy','pandas','scipy','pytensor','bartrs','scikit-learn','h5py','h5netcdf']
versions={}
for package in packages:
    try:versions[package]=md.version(package)
    except md.PackageNotFoundError:versions[package]='NOT_INSTALLED'
print(json.dumps({'python':platform.python_version(),'versions':versions,'required_python':'3.12.14'},indent=2))
