-- ADR 0013 witness fixture C (reveal-only trap): only EFFECT_REVEAL_ONFIELD. The packed position
-- carries POS_REVEAL (0x80) but the public bit must stay false: reveal is not public.
local s,id=GetID()
function s.initial_effect(c)
	local r=Effect.CreateEffect(c)
	r:SetType(EFFECT_TYPE_SINGLE)
	r:SetCode(EFFECT_REVEAL_ONFIELD)
	r:SetCondition(s.rcond)
	c:RegisterEffect(r)
end
function s.rcond(e)
	if PW_ARMED then PW_REVEALED = 1 end
	return true
end
