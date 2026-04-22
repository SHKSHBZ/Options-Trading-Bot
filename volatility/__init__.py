"""Volatility forecasting and vol-arb signal stack.

Modules:
  realized   : realized-variance estimators from intraday returns
  har_rv     : HAR-RV model (Corsi 2009)
  iv_surface : ATM IV extraction from the options chain
  spread     : implied-realized spread → short-vol entry signal
"""
