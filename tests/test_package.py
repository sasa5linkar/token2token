def test_public_import_surface():
    import token2token

    assert token2token.Token2token
    assert token2token.Word2word
    assert token2token.adapt_tokenizer

