import math
import unittest

from financial_math import black_scholes_greeks, implied_volatility


class TestBlackScholes(unittest.TestCase):
    def setUp(self):
        self.S = 100.0
        self.K = 100.0
        self.T = 1.0
        self.r = 0.05
        self.sigma = 0.2

    def test_call_pricing(self):
        g = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call')
        self.assertAlmostEqual(g['price'], 10.4506, delta=0.01)
        self.assertAlmostEqual(g['delta'], 0.6368, delta=0.001)
        self.assertAlmostEqual(g['gamma'], 0.01876, delta=0.001)
        self.assertAlmostEqual(g['vega'], 0.3752, delta=0.01)
        self.assertAlmostEqual(g['theta'], -0.01757, delta=0.001)

    def test_put_pricing(self):
        g = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'put')
        self.assertAlmostEqual(g['price'], 5.5735, delta=0.01)
        self.assertAlmostEqual(g['delta'], -0.3632, delta=0.001)

    def test_put_call_parity(self):
        call = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call')
        put = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'put')
        # C - P == S - K*exp(-rT) (no dividends)
        lhs = call['price'] - put['price']
        rhs = self.S - self.K * math.exp(-self.r * self.T)
        self.assertAlmostEqual(lhs, rhs, delta=1e-6)

    def test_put_theta_sign_is_corrected(self):
        # Put theta at ATM with positive r is near zero but typically slightly
        # negative; it must never be MORE negative than call theta (the old
        # bug made put theta ~= call theta - 2*r*K*exp(-rT)).
        call = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call')
        put = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'put')
        # Identity: theta_call - theta_put == -r*K*exp(-rT)/365
        expected = -self.r * self.K * math.exp(-self.r * self.T) / 365.0
        self.assertAlmostEqual(call['theta'] - put['theta'], expected, delta=1e-5)

    def test_expired_call(self):
        g = black_scholes_greeks(S=110, K=100, T=0, r=self.r, sigma=self.sigma, option_type='call')
        self.assertEqual(g['price'], 10.0)
        self.assertEqual(g['delta'], 1.0)

    def test_expired_put(self):
        # ITM put: delta must be -1, not 0 (the pre-fix bug)
        g = black_scholes_greeks(S=90, K=100, T=0, r=self.r, sigma=self.sigma, option_type='put')
        self.assertEqual(g['price'], 10.0)
        self.assertEqual(g['delta'], -1.0)

    def test_invalid_option_type_raises(self):
        with self.assertRaises(ValueError):
            black_scholes_greeks(100, 100, 1, 0.05, 0.2, option_type='banana')

    def test_dividend_yield_reduces_call_price(self):
        g0 = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call', q=0.0)
        gq = black_scholes_greeks(self.S, self.K, self.T, self.r, self.sigma, 'call', q=0.05)
        self.assertLess(gq['price'], g0['price'])


class TestImpliedVolatility(unittest.TestCase):
    def test_round_trip(self):
        S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.25
        market = black_scholes_greeks(S, K, T, r, sigma, 'call')['price']
        iv = implied_volatility(market, S, K, T, r, 'call')
        self.assertAlmostEqual(iv, sigma, delta=1e-4)

    def test_non_positive_market_returns_nan(self):
        self.assertTrue(math.isnan(implied_volatility(0.0, 100, 100, 1, 0.05)))

    def test_negative_sigma_guess_recovers(self):
        # Force an aggressive starting point; solver must still converge, not crash.
        S, K, T, r, sigma = 100.0, 120.0, 0.5, 0.05, 0.4
        market = black_scholes_greeks(S, K, T, r, sigma, 'call')['price']
        iv = implied_volatility(market, S, K, T, r, 'call', initial_sigma=0.01)
        self.assertAlmostEqual(iv, sigma, delta=1e-3)


if __name__ == '__main__':
    unittest.main()
