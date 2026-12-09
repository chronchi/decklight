-- ADR 0013 witness fixture C (no-write control): the reveal effect is available but writes no
-- state, so the public condition stays false while position still carries POS_REVEAL.
local s,id=GetID()
function s.initial_effect(c)
	local r=Effect.CreateEffect(c)
	r:SetType(EFFECT_TYPE_SINGLE)
	r:SetCode(EFFECT_REVEAL_ONFIELD)
	r:SetCondition(s.rcond)
	c:RegisterEffect(r)
	local p=Effect.CreateEffect(c)
	p:SetType(EFFECT_TYPE_SINGLE)
	p:SetCode(EFFECT_PUBLIC)
	p:SetCondition(s.pcond)
	c:RegisterEffect(p)
end
function s.rcond(e)
	return true
end
function s.pcond(e)
	return PW_REVEALED ~= nil
end
