-- ADR 0013 later-legal-action fixture (arm control, no write): the same armed-gated public
-- predicate evaluates true inside the D1 query but writes no Lua state, so the later hand spell
-- must stay unavailable even though the witness row reports `evaluated=1` and `effect=1`.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	if PW_ARMED then return true end
	return false
end
