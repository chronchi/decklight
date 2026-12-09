-- ADR 0013 witness fixture C: MyCard-only EFFECT_REVEAL_ONFIELD whose condition writes a flag
-- that the public condition reads. QUERY_POSITION evaluates the reveal effect before the public
-- insertion point, so this fixture is the reveal-before-public state trap.
-- EFFECT_REVEAL_ONFIELD has no EDOPro counterpart (no definition in third_party/ygopro-core).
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
	if PW_ARMED then PW_REVEALED = 1 end
	return true
end
function s.pcond(e)
	return PW_REVEALED ~= nil
end
